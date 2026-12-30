"""Quick accuracy eval: MMLU (sample) + GPQA-Diamond (sample), greedy, against the local server."""
import json, re, time, urllib.request, random, sys
import pyarrow.parquet as pq

URL = "http://127.0.0.1:8888/v1/chat/completions"

def ask(prompt, think=False, maxtok=512, temp=0.0):
    body = {"model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": maxtok, "temperature": temp,
            "chat_template_kwargs": {"enable_thinking": think}}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(r, timeout=600) as resp:
        d = json.load(resp)
    m = d["choices"][0]["message"]
    return (m.get("content") or ""), (m.get("reasoning_content") or ""), time.time() - t0

def parse_letter(text, pattern=None):
    if pattern:
        m = re.search(pattern, text)
        if m: return m.group(1).upper()
    # first standalone capital letter A-D in the content
    for m in re.finditer(r"\b([A-D])\b", text):
        return m.group(1).upper()
    return None

def run_mmlu(n=200, seed=42):
    t = pq.read_table("/home/jtjisgod/mmlu_test.parquet")
    rows = t.to_pylist()
    random.Random(seed).shuffle(rows)
    sample = rows[:n]
    correct = 0
    errors = []
    t0 = time.time()
    for i, r in enumerate(sample):
        choices = r["choices"] if isinstance(r["choices"], list) else json.loads(r["choices"])
        prompt = (
            "Answer the following multiple choice question. Reply with only the letter (A, B, C, or D).\n\n"
            f"Question: {r['question']}\n" +
            "\n".join(f"{chr(65+j)}. {c}" for j, c in enumerate(choices)) +
            "\nAnswer:"
        )
        out, _, _ = ask(prompt, think=False, maxtok=16)
        pick = parse_letter(out)
        gold = chr(65 + int(r["answer"]))
        if pick == gold:
            correct += 1
        else:
            errors.append((r["subject"], pick, gold))
        if (i + 1) % 50 == 0:
            print(f"mmlu {i+1}/{n}: {correct}/{i+1} ({correct/(i+1)*100:.1f}%) [{time.time()-t0:.0f}s]", flush=True)
    print(f"MMLU final: {correct}/{n} = {correct/n*100:.1f}%  ({time.time()-t0:.0f}s)", flush=True)
    return correct, n

def run_gpqa(n=60, seed=7, think=True):
    t = pq.read_table("/home/jtjisgod/gpqa_diamond.parquet")
    rows = t.to_pylist()
    random.Random(seed).shuffle(rows)
    sample = rows[:n]
    correct = 0
    t0 = time.time()
    for i, r in enumerate(sample):
        sol = r["solution"]
        m = re.search(r"\\boxed\{([A-D])\}", sol)
        gold = m.group(1).upper() if m else None
        if gold is None: continue
        out, rc, dt = ask(r["problem"], think=think, maxtok=4096)
        m2 = re.search(r"\\boxed\s*\{?\s*([A-D])", out)
        pick = m2.group(1).upper() if m2 else parse_letter(out)
        if pick == gold:
            correct += 1
        if (i + 1) % 10 == 0:
            print(f"gpqa {i+1}/{n}: {correct}/{i+1} ({(correct/(i+1))*100:.1f}%) [{time.time()-t0:.0f}s]", flush=True)
    print(f"GPQA-Diamond final: {correct}/{n} = {correct/n*100:.1f}% ({time.time()-t0:.0f}s)", flush=True)
    return correct, n

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "mmlu"
    if what == "mmlu":
        run_mmlu(int(sys.argv[2]) if len(sys.argv) > 2 else 200)
    else:
        run_gpqa(int(sys.argv[2]) if len(sys.argv) > 2 else 60,
                 think=(len(sys.argv) < 4 or sys.argv[3] != "nothink"))
