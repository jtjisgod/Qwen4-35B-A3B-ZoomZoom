import json, time, threading, urllib.request, uuid

URL = "http://127.0.0.1:8888/v1/chat/completions"
def complete(prompt, maxtok):
    body = {"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":prompt}],"max_tokens":maxtok,"temperature":0.0,"chat_template_kwargs":{"enable_thinking":False}}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    t0=time.time()
    with urllib.request.urlopen(r, timeout=900) as resp:
        d=json.load(resp)
    return d["usage"]["prompt_tokens"], d["usage"]["completion_tokens"], time.time()-t0

def ttft(prompt):
    body = {"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":prompt}],"max_tokens":64,"temperature":0.0,"stream":True,"chat_template_kwargs":{"enable_thinking":False}}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    t0=time.time()
    with urllib.request.urlopen(r, timeout=900) as resp:
        for line in resp:
            if not line.startswith(b"data: "): continue
            try: j=json.loads(line[6:])
            except: continue
            d=(j.get("choices") or [{}])[0].get("delta") or {}
            if d.get("content") or d.get("reasoning_content"): return time.time()-t0
    return time.time()-t0

def conc(n, maxtok=400):
    prompt=("Explain in detail how the internet works, covering packets, DNS, TCP and HTTP. " + str(uuid.uuid4())[:8])
    res=[None]*n
    def one(i):
        try: res[i]=complete(prompt, maxtok)
        except Exception as e: res[i]=(0,0,repr(e)[:60])
    ts=[threading.Thread(target=one,args=(i,)) for i in range(n)]
    t0=time.time()
    for t in ts: t.start()
    for t in ts: t.join()
    wall=time.time()-t0
    tot=sum(r[1] for r in res if r)
    return {"c":n,"out":tot,"wall_s":round(wall,2),"agg_tok_s":round(tot/wall,1)}

def ctx(target):
    unit="The quick brown fox jumps over the lazy dog near the river bank. "
    n=max(1,int(target/11))
    prompt="Write one short paragraph about the sea. (ref " + str(uuid.uuid4())[:8] + ") " + unit*n
    pt, ct, dt = complete(prompt, 160)
    tf = ttft(prompt[:200] + " " + str(uuid.uuid4())[:6])  # not comparable; skip ttft for long
    # measure TTFT on the same long prompt via fresh unique nonce stream
    tf = ttft(prompt)
    dec = (ct-1)/max(dt-tf,1e-3) if ct>1 else 0
    return {"target":target,"prompt_tokens":pt,"out":ct,"ttft_s":round(tf,2),"total_s":round(dt,2),"decode_tok_s":round(dec,1)}

complete("warm up", 20)
print("== concurrency (prose prompt, greedy) ==", flush=True)
out={}
for n in (1,2,4,8):
    r=conc(n); out.setdefault("concurrency",{})[n]=r; print(r, flush=True)
print("== context (unique prompts, prose out 160) ==", flush=True)
for tgt in (4096,32768,100000):
    r=ctx(tgt); out.setdefault("context",{})[tgt]=r; print(r, flush=True)
json.dump(out, open("/tmp/bench_std2.json","w"), indent=1)
