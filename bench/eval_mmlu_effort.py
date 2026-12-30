"""MMLU 200-question sample (same seed 42) at reasoning_effort=max, thinking on, greedy."""
import json, re, time, urllib.request, random, sys
import pyarrow.parquet as pq

URL = "http://127.0.0.1:8888/v1/chat/completions"

def ask(prompt, effort="max", maxtok=4096):
    body = {"model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": maxtok, "temperature": 0.0,
            "reasoning_effort": effort,
            "chat_template_kwargs": {"enable_thinking": True}}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(r, timeout=900) as resp:
        d = json.load(resp)
    ch = d["choices"][0]; m = ch["message"]
    return (m.get("content") or ""), ch.get("finish_reason"), d["usage"]["completion_tokens"], time.time() - t0

def parse_letter(text):
    m = re.search(r"\\boxed\s*\{?\s*([A-D])", text)
    if m: return m.group(1).upper()
    m = re.search(r"\b([A-D])\b", text)
    return m.group(1).upper() if m else None

def main(n=200, seed=42, effort="max"):
    t = pq.read_table("/home/jtjisgod/mmlu_test.parquet")
    rows = t.to_pylist()
    random.Random(seed).shuffle(rows)
    sample = rows[:n]
    correct = 0; trunc = 0; t0 = time.time(); times = []
    for i, r in enumerate(sample):
        choices = r["choices"] if isinstance(r["choices"], list) else json.loads(r["choices"])
        prompt = ("Answer the following multiple choice question. Reply with only the letter (A, B, C, or D).\n\n"
                  f"Question: {r['question']}\n" +
                  "\n".join(f"{chr(65+j)}. {c}" for j, c in enumerate(choices)) + "\nAnswer:")
        out, fin, ct, dt = ask(prompt, effort=effort, maxtok=4096)
        pick = parse_letter(out)
        gold = chr(65 + int(r["answer"]))
        if pick == gold: correct += 1
        if fin == "length": trunc += 1
        times.append(dt)
        if (i + 1) % 25 == 0:
            avg = sum(times[-25:]) / 25
            print(f"mmlu-max {i+1}/{n}: {correct}/{i+1} ({correct/(i+1)*100:.1f}%) avg {avg:.1f}s/q trunc={trunc} [{time.time()-t0:.0f}s]", flush=True)
    print(f"MMLU effort={effort} final: {correct}/{n} = {correct/n*100:.1f}% (truncated={trunc}, {time.time()-t0:.0f}s)", flush=True)

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200,
         int(sys.argv[2]) if len(sys.argv) > 2 else 42,
         sys.argv[3] if len(sys.argv) > 3 else "max")
