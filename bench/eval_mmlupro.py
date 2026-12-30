"""MMLU-Pro local eval (TIGER-Lab/MMLU-Pro test, sample), greedy, reasoning_effort=max, thinking on."""
import json, re, time, urllib.request, random, sys
import pyarrow.parquet as pq

URL = "http://127.0.0.1:8888/v1/chat/completions"
LETTERS = "ABCDEFGHIJ"

def ask(prompt, effort="max", maxtok=8192):
    body = {"model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": maxtok, "temperature": 0.0,
            "reasoning_effort": effort,
            "chat_template_kwargs": {"enable_thinking": True}}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(r, timeout=1200) as resp:
        d = json.load(resp)
    ch = d["choices"][0]; m = ch["message"]
    return (m.get("content") or ""), ch.get("finish_reason"), d["usage"]["completion_tokens"], time.time() - t0

def parse(text):
    m = re.search(r"\\boxed\s*\{?\s*([A-J])\b", text)
    if m: return m.group(1)
    m = re.search(r"\b([A-J])\b", text)
    return m.group(1) if m else None

def main(n=200, seed=42, effort="max", maxtok=8192):
    t = pq.read_table("/home/jtjisgod/mmlu_pro_test.parquet")
    rows = t.to_pylist()
    random.Random(seed).shuffle(rows)
    sample = rows[:n]
    correct = 0; trunc = 0; t0 = time.time(); times = []
    for i, r in enumerate(sample):
        opts = r["options"] if isinstance(r["options"], list) else json.loads(r["options"])
        prompt = ("Answer the following multiple choice question. Reply with only the letter ("
                  + ", ".join(LETTERS[:len(opts)]) + ").\n\n"
                  f"Question: {r['question']}\n" +
                  "\n".join(f"{LETTERS[j]}. {o}" for j, o in enumerate(opts)) + "\nAnswer:")
        out, fin, ct, dt = ask(prompt, effort=effort, maxtok=maxtok)
        pick = parse(out)
        gold = LETTERS[int(r["answer_index"])]
        if pick == gold: correct += 1
        if fin == "length": trunc += 1
        times.append(dt)
        if (i + 1) % 10 == 0:
            avg = sum(times[-10:]) / 10
            print(f"mmlupro {i+1}/{n}: {correct}/{i+1} ({correct/(i+1)*100:.1f}%) avg {avg:.1f}s/q trunc={trunc} [{time.time()-t0:.0f}s]", flush=True)
    print(f"MMLU-Pro effort={effort} final: {correct}/{n} = {correct/n*100:.1f}% (trunc={trunc}, {time.time()-t0:.0f}s)", flush=True)

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200,
         int(sys.argv[2]) if len(sys.argv) > 2 else 42,
         sys.argv[3] if len(sys.argv) > 3 else "max",
         int(sys.argv[4]) if len(sys.argv) > 4 else 8192)
