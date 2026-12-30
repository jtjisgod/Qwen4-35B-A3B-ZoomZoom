"""GPQA-Diamond at reasoning_effort=max (template xhigh), thinking on, greedy, max_tokens 8192."""
import json, re, time, urllib.request, random, sys
import pyarrow.parquet as pq

URL = "http://127.0.0.1:8888/v1/chat/completions"

def ask(prompt, effort, maxtok=8192):
    body = {"model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": maxtok, "temperature": 0.0,
            "reasoning_effort": effort,
            "chat_template_kwargs": {"enable_thinking": True}}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(r, timeout=1800) as resp:
        d = json.load(resp)
    ch = d["choices"][0]
    m = ch["message"]
    return (m.get("content") or ""), ch.get("finish_reason"), d["usage"]["completion_tokens"], time.time() - t0

def main(effort="max", n=40, seed=7):
    t = pq.read_table("/home/jtjisgod/gpqa_diamond.parquet")
    rows = t.to_pylist()
    random.Random(seed).shuffle(rows)
    sample = rows[:n]
    correct = 0; trunc = 0; t0 = time.time()
    for i, r in enumerate(sample):
        gold = re.search(r"\\boxed\{([A-D])\}", r["solution"]).group(1).upper()
        out, fin, ct, dt = ask(r["problem"], effort)
        m2 = re.search(r"\\boxed\s*\{?\s*([A-D])", out)
        pick = m2.group(1).upper() if m2 else None
        if pick is None:
            m3 = re.search(r"\b([A-D])\b", out)
            pick = m3.group(1).upper() if m3 else None
        if fin == "length": trunc += 1
        if pick == gold: correct += 1
        print(f"{i+1}/{n} pick={pick} gold={gold} {'ok' if pick==gold else 'x'} fin={fin} ct={ct} {dt:.1f}s", flush=True)
    print(f"GPQA-Diamond effort={effort} n={n}: {correct}/{n} = {correct/n*100:.1f}% (truncated={trunc}, {time.time()-t0:.0f}s)", flush=True)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "max",
         int(sys.argv[2]) if len(sys.argv) > 2 else 40)
