"""Repeat the original translation and summarization prompts with another model pair."""
import argparse
from pathlib import Path
import random

from analyze import read_rows
from benchmark import WARMUPS, append, chat, digest, server, workloads
from extension import llama_chat


CAP = 256
FAMILIES = {
    "qwen": ("Qwen3.5-9B", "Qwen3.5-0.8B", chat),
    "llama": ("Llama-3.1-8B-Instruct", "Llama-3.2-1B-Instruct", llama_chat),
}


def jobs_for_pass(rows, rep):
    # Match the archived 256-token subsequence of the original shuffled jobs.
    jobs = [(row, cap) for row in rows for cap in (64, CAP)]
    random.Random(701 + rep).shuffle(jobs)
    return [row for row, cap in jobs if cap == CAP]


def run_block(args, jobs, rep, k, template):
    tag = f"r{rep}-k{k}"
    dest = args.out / f"{tag}.jsonl"
    if dest.exists():
        existing = [row for row in read_rows(args.out) if row["rep"] == rep and row["k"] == k]
        if [(row["qid"], row["cap"]) for row in existing] != [(job["qid"], CAP) for job in jobs]:
            raise ValueError(f"Unexpected completed block {tag}")
        return
    partial = dest.with_suffix(".partial")
    if partial.exists():
        raise ValueError(f"Archive the interrupted block {partial} before retrying it")
    with server(args, k, tag) as client:
        for text in WARMUPS:
            client.complete(client.tokenize(text, template), 24, [])
        prompts = {row["qid"]: client.tokenize(row["text"], template) for row in jobs}
        for job in jobs:
            prompt = prompts[job["qid"]]
            if len(prompt) + CAP > 4096:
                raise ValueError(f"Context budget exceeded for {job['qid']}")
            stats, _ = client.complete(prompt, CAP, [])
            row = {name: job[name] for name in ("qid", "task", "band")}
            append(partial, {**row, **stats, "rep": rep, "k": k, "cap": CAP,
                             "input_tokens": len(prompt), "prompt_sha256": digest(prompt)})
    partial.replace(dest)
    print(f"{tag} complete ({len(jobs)} requests)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "models", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--port", type=int, default=18742)
    args = parser.parse_args()
    target, draft, template = FAMILIES[args.family]
    args.target = args.models / f"{target}-BF16.gguf"
    args.draft = args.models / f"{draft}-BF16.gguf"
    rows = workloads(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    for rep, order in enumerate(((0, 8), (8, 0))):
        jobs = jobs_for_pass(rows, rep)
        for k in order:
            run_block(args, jobs, rep, k, template)
    (args.out / "DONE").write_text("complete\n")


if __name__ == "__main__":
    main()
