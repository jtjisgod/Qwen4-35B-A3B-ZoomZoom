#!/usr/bin/env python3
"""Throughput bench for the Qwen4-35B-A3B Hibana stack.

Four workloads (upstream recipe's set), 3 runs each, median reported.
Usage: python bench.py [--url http://127.0.0.1:8888] [--runs 3]
"""
import argparse
import json
import statistics
import time
import urllib.request

CASES = [
    ("prose_greedy",  "Explain how HTTP works in depth.", 0.0, False),
    ("prose_sampled", "Describe the history of computing.", 1.0, False),
    ("code_greedy",   "Write a python module implementing a rate limiter with comments.", 0.0, False),
    ("agent_sampled", "You are a coding agent. Read a file, fix a bug where the loop skips the last element, write tests. Plan steps.", 1.0, True),
]

def gen(url, model, prompt, temp, think, maxtok=700):
    body = {"model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": maxtok, "temperature": temp,
            "chat_template_kwargs": {"enable_thinking": think}}
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=180))
    ct = d["usage"]["completion_tokens"]
    return ct, time.time() - t0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    url = args.url.rstrip("/") + "/v1/chat/completions"

    gen(url, args.model, "warmup", 0.0, False, 50)  # warm the caches/graphs
    out = {}
    for label, prompt, temp, think in CASES:
        runs = []
        for _ in range(args.runs):
            ct, sec = gen(url, args.model, prompt, temp, think)
            runs.append(round(ct / sec, 1))
        out[label] = {"tok_s": runs, "median": statistics.median(runs)}
        print(f"{label}: {runs} median {statistics.median(runs)} tok/s", flush=True)
    with open("bench_result.json", "w") as f:
        json.dump(out, f, indent=1)
    print("saved bench_result.json")

if __name__ == "__main__":
    main()
