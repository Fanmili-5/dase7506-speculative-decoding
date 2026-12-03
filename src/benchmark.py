"""Single-request paired benchmark of external draft-model decoding in llama.cpp."""
import argparse
import contextlib
import hashlib
import http.client
import json
import random
import subprocess
import time
from pathlib import Path


DATA_SHA = "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04"
WARMUPS = ["Write three sentences about an apple orchard.",
           "Summarize the following report in two sentences. " + "The tram runs every hour. " * 80]
ORDER = [[0, 2, 4, 8], [8, 4, 2, 0]]


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def workloads(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DATA_SHA, "Unexpected data revision"
    all_rows = [json.loads(line) for line in path.read_text().splitlines()]
    chosen = []
    for category in ["translation", "summarization"]:
        rows = sorted((r for r in all_rows if r["category"] == category),
                      key=lambda r: (len(r["turns"][0]), r["question_id"]))
        # Select eight of the shortest and eight of the longest twenty by stable hash.
        for band, pool in [("short", rows[:20]), ("long", rows[-20:])]:
            for row in sorted(pool, key=lambda r: digest(["dase7506", r["question_id"]]))[:8]:
                chosen.append(dict(qid=row["question_id"], task=category, band=band, text=row["turns"][0]))
    return chosen


def chat(text):
    return "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def copy_controls():
    # A separate, intentionally predictable diagnostic selected after the small pilot.
    patterns = ["red blue green yellow", "01 02 03 04 05 06 07 08",
                "North East South West", "alpha | beta | gamma | delta"]
    return [dict(qid=9001+i, task="copy", band="diagnostic",
                 text="Copy the following text exactly, without a preamble or code block.\n\n"
                      + "\n".join([pattern]*40))
            for i,pattern in enumerate(patterns)]


class Client:
    def __init__(self, port):
        self.http = http.client.HTTPConnection("127.0.0.1", port, timeout=120)

    def request(self, method, path, body=None):
        self.http.request(method, path, json.dumps(body).encode() if body is not None else None,
                          {"Content-Type": "application/json"})
        response = self.http.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path} HTTP {response.status}: {response.read()[:600]}")
        return response

    def tokenize(self, text, template=chat):
        return json.load(self.request("POST", "/tokenize", {
            "content": template(text), "parse_special": True, "add_special": False}))["tokens"]

    def complete(self, prompt, cap, text_buffer=None):
        body = {"prompt": prompt, "n_predict": cap, "temperature": 0, "seed": 23,
                "stream": True, "return_tokens": True, "cache_prompt": False,
                "samplers": ["top_k"], "top_k": 1}
        start = time.perf_counter()
        response = self.request("POST", "/completion", body)
        ids, first, last_token, end, final = [], None, None, None, None
        for line in response:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            event = json.loads(line[5:])
            stamp = time.perf_counter()
            if event.get("stop"):
                final, end = event, stamp
            elif event.get("tokens"):
                if first is None:
                    first = stamp
                last_token = stamp
                ids.extend(event["tokens"])
                if text_buffer is not None:
                    text_buffer.append(event.get("content", ""))
        if not final or not ids:
            raise RuntimeError(f"No completion or token IDs: {final}")
        t = final["timings"]
        n = final["tokens_predicted"]
        streamed = len(ids)
        extra = {}
        if text_buffer is not None:
            text = "".join(text_buffer)
            extra.update(text_sha256=hashlib.sha256(text.encode()).hexdigest(), audited_replay=False)
        if streamed != n:
            # llama.cpp withholds a partial UTF-8 character, emitting its full text but
            # only the last token ID once it is complete. Retrieve the sampled IDs
            # outside the timed interval and verify the replay against delivered text.
            if text_buffer is None:
                raise RuntimeError(f"Token-count gap: stream={streamed}, engine={n}")
            replay = json.load(self.request("POST", "/completion", {**body, "stream": False}))
            ids = replay["tokens"]
            if replay["content"] != text or len(ids) != n:
                raise RuntimeError("Non-streaming replay failed output or token-count check.")
            extra["audited_replay"] = True
        return dict(wall_s=end-start, ttft_s=first-start, after_first_s=last_token-first,
                    n_stream=streamed, n_engine=n, prompt_n=t["prompt_n"],
                    prompt_ms=t["prompt_ms"], decode_ms=t["predicted_ms"],
                    proposed=t.get("draft_n", 0), accepted=t.get("draft_n_accepted", 0),
                    stop=final.get("stop_type"), cached=final.get("tokens_cached", 0),
                    output_sha256=digest(ids), **extra), ids


def append(path, record):
    with path.open("a") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")
        f.flush()


@contextlib.contextmanager
def server(args, k, tag, spec_args=None):
    cmd = [str(args.server), "-m", str(args.target), "-ngl", "99", "-fa", "on",
           "--host", "127.0.0.1", "--port", str(args.port), "--parallel", "1",
           "-c", "4096", "-b", "512", "-ub", "512", "--no-cache-prompt", "--cache-ram", "0",
           "--metrics", "-t", "4"]
    if spec_args is not None:
        cmd += spec_args
    elif k:
        cmd += ["--spec-type", "draft-simple", "-md", str(args.draft), "-ngld", "99",
                "--spec-draft-n-max", str(k), "--spec-draft-n-min", "1", "--spec-draft-p-min", "0"]
    append(args.out / "commands.jsonl", {"tag": tag, "args": cmd})
    # GPU-level memory/clock trace with one exclusive worker on device 0.
    fields = "timestamp,memory.used,clocks.sm,power.draw,utilization.gpu"
    with (args.out / (tag+".log")).open("w") as log, (args.out / (tag+".gpu.csv")).open("w") as trace:
        monitor = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu="+fields,
                                    "--format=csv,noheader,nounits", "-lms", "500"], stdout=trace)
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(240):
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited; inspect {log.name}")
                probe = Client(args.port)
                try:
                    data = json.load(probe.request("GET", "/health"))
                    if data.get("status") == "ok":
                        break
                except (OSError, RuntimeError):
                    time.sleep(0.5)
                finally:
                    probe.http.close()
            else:
                raise RuntimeError("Server readiness timeout")
            client = Client(args.port)
            try:
                yield client
            finally:
                client.http.close()
        finally:
            process.terminate()
            try:
                process.wait(20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            monitor.terminate()
            monitor.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["server", "target", "draft", "data", "out"]:
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--port", type=int, default=18742)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--diagnostic", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if (args.out / "DONE").exists():
        raise SystemExit("This output directory contains a completed run.")
    rows = workloads(args.data)
    caps = [64, 256]
    schedule = ORDER
    if args.pilot:
        rows = [rows[i] for i in [0, 8, 16, 24]]
        caps, schedule = [48], [[0, 4]]
    elif args.diagnostic:
        rows, caps, schedule = copy_controls(), [128], [[0, 4, 8], [8, 4, 0]]
    for rep, order in enumerate(schedule):
        for k in order:
            tag = f"r{rep}-k{k}"
            dest = args.out / (tag+".jsonl")
            if dest.exists():
                completed = [json.loads(s) for s in dest.read_text().splitlines()]
                if len(completed) == len(rows)*len(caps) and len({(v["qid"], v["cap"]) for v in completed}) == len(completed):
                    continue
                raise RuntimeError(f"Partial block {tag}. Archive its files then restart the block.")
            with server(args, k, tag) as client:
                for w in WARMUPS:
                    client.complete(client.tokenize(w), 24)
                tokenized = {r["qid"]: client.tokenize(r["text"]) for r in rows}
                jobs = [(r, cap) for r in rows for cap in caps]
                random.Random(701+rep).shuffle(jobs)
                for r, cap in jobs:
                    prompt = tokenized[r["qid"]]
                    stats, ids = client.complete(prompt, cap)
                    key = {"rep": rep, "k": k, "qid": r["qid"], "cap": cap}
                    append(args.out / (tag+".tokens.private"), {**key, "ids": ids})
                    append(dest, {**key, "task": r["task"], "band": r["band"],
                                  "input_tokens": len(prompt), "prompt_sha256": digest(prompt), **stats})
                print(f"{tag} complete ({len(jobs)} requests)", flush=True)
    (args.out / "DONE").write_text("complete\n")


if __name__ == "__main__":
    main()
