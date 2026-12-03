"""Held-out experiment on external drafting, prompt lookup and docstring restoration."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import random
import time

from benchmark import WARMUPS, append, chat, digest, server
from extension import llama_chat
from score_repairs import code_block, problem_set

MODES = ("ordinary", "neural", "hybrid", "lookup")
FORMATS = ("full", "restore")
FAMILIES = {
    "llama": ("Llama-3.1-8B-Instruct", "Llama-3.2-1B-Instruct", 8, llama_chat),
    "qwen": ("Qwen3.5-9B", "Qwen3.5-0.8B", 16, chat),
}


def prompts(task):
    problem = task["prompt"] + task["buggy_solution"]
    instruction = "Fix the bug in the following Python function so that it satisfies its docstring. "
    return {
        "full": instruction + "Return the complete corrected function, including imports and its docstring, in one Python code block.\n\n" + problem,
        "restore": instruction + "Return the complete corrected function, including imports, in one Python code block. Omit the entry-point docstring; it will be restored from the input.\n\n" + problem,
    }


def entry(tree, name):
    # The last top-level definition is the one the official tests would call.
    return next((n for n in reversed(tree.body) if isinstance(n, ast.FunctionDef) and n.name == name), None)


def deliver(answer, source, name, output_format):
    code = code_block(answer)
    if output_format == "full":
        return code
    if output_format not in ("restore","fullnorm","omit","anchor"):
        raise ValueError(f"Unknown output format {output_format}")
    original = entry(ast.parse(source), name)
    doc = ast.get_docstring(original, clean=False)
    if doc is None:
        raise ValueError(f"No source docstring for {name}")
    try:
        function = entry(ast.parse(code), name)
    except (SyntaxError, ValueError):
        return code
    if function is None or ast.get_docstring(function, clean=False) == doc:
        return code
    first = function.body[0]
    lines = code.encode().splitlines(keepends=True)
    start = sum(map(len, lines[:first.lineno-1])) + first.col_offset
    literal = repr(doc).encode()
    if ast.get_docstring(function, clean=False) is not None:
        end = sum(map(len, lines[:first.end_lineno-1])) + first.end_col_offset
        return (code.encode()[:start] + literal + code.encode()[end:]).decode()
    decorators = getattr(first, "decorator_list", [])
    if decorators:
        line = lines[decorators[0].lineno-1]
        offset = len(line) - len(line.lstrip(b" \t"))
        start = sum(map(len, lines[:decorators[0].lineno-1])) + offset
    else:
        line, offset = lines[first.lineno-1], first.col_offset
    indent = line[:offset]
    insertion = literal + (b"; " if indent.strip() else b"\n" + indent)
    return (code.encode()[:start] + insertion + code.encode()[start:]).decode()


def command(mode, k, draft):
    specs = []
    if mode in ("lookup", "hybrid"):
        specs += ["ngram-simple"]
    if mode in ("neural", "hybrid"):
        specs += ["draft-simple"]
    args = ["--spec-type", ",".join(specs)] if specs else []
    if "ngram-simple" in specs:
        args += ["--spec-ngram-simple-size-n", "12", "--spec-ngram-simple-size-m", "48",
                 "--spec-ngram-simple-min-hits", "1"]
    if "draft-simple" in specs:
        args += ["-md", str(draft), "-ngld", "99", "--spec-draft-n-max", str(k),
                 "--spec-draft-n-min", "1", "--spec-draft-p-min", "0"]
    return args


def measure(client, task, q, fmt, family, mode, rep, template, prepared_text=None, prep_s=0.):
    text = prompts(task)[fmt] if prepared_text is None else prepared_text
    token_ids = client.tokenize(text, template)
    if len(token_ids)+512 > 4096:
        raise ValueError("Context overflow")
    pieces = []
    r, _ = client.complete(token_ids, 512, pieces)
    text = "".join(pieces)
    start = time.perf_counter()
    code = deliver(text, task["prompt"] + task["buggy_solution"], task["entry_point"], fmt)
    post = time.perf_counter() - start
    if r["prompt_n"] != len(token_ids):
        raise ValueError("Cached or incomplete prefill")
    return dict(r, family=family, mode=mode, format=fmt, rep=rep,
                qid=q, cap=512, prompt_sha256=digest(token_ids), input_tokens=len(token_ids),
                post_s=post, delivery_s=r["wall_s"]+post+prep_s, answer=text,
                code_sha256=hashlib.sha256(code.encode()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("server", "models", "data", "out"):
        p.add_argument("--"+arg, required=True, type=Path)
    p.add_argument("--family", choices=FAMILIES, required=True)
    p.add_argument("--port", type=int, default=18742)
    args = p.parse_args()
    tasks = problem_set(args.data/"humanevalfix.jsonl")
    ids = sorted(tasks, key=lambda q: digest(["dase7506-extension-1", q]))[80:112]
    target, draft, k, template = FAMILIES[args.family]
    args.target = args.models/(target+"-BF16.gguf")
    args.draft = args.models/(draft+"-BF16.gguf")
    args.out.mkdir(exist_ok=True, parents=True)
    for rep in (0, 1):
        modes = MODES if (rep == 0) == (args.family == "llama") else MODES[::-1]
        jobs = [(q, fmt) for q in ids for fmt in FORMATS]
        random.Random(75061+rep).shuffle(jobs)
        for mode in modes:
            tag = f"r{rep}-{mode}"
            dest = args.out/(tag+".jsonl")
            if dest.exists():
                old = list(map(json.loads, dest.read_text().splitlines()))
                if ([(r["qid"], r["format"]) for r in old] != jobs
                    or any((r["family"], r["mode"], r["rep"], r["cap"]) !=
                           (args.family, mode, rep, 512) for r in old)):
                    raise ValueError(f"Archive incomplete block before retrying: {tag}")
                continue
            with server(args, 0, tag, spec_args=command(mode, k, args.draft)) as client:
                for w in WARMUPS:
                    client.complete(client.tokenize(w, template), 24, [])
                for q, fmt in jobs:
                    append(dest, measure(client, tasks[q], q, fmt, args.family, mode, rep, template))
            print(args.family, tag, "complete", flush=True)
    (args.out/"DONE").write_text("complete\n")


if __name__ == "__main__":
    main()
