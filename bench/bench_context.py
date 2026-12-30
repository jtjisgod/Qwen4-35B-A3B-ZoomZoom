import json, time, urllib.request, uuid

URL = "http://127.0.0.1:8888/v1/chat/completions"
def stream_measure(prompt, maxtok=200):
    body = {"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":prompt}],
            "max_tokens":maxtok,"temperature":0.0,"stream":True,
            "stream_options":{"include_usage":True},
            "chat_template_kwargs":{"enable_thinking":False}}
    r = urllib.request.Request(URL, data=json.dumps(body).encode(),
                               headers={"Content-Type":"application/json"})
    t0=time.time(); first=None; last=None; chunks=0; usage=None; pt=None
    with urllib.request.urlopen(r, timeout=900) as resp:
        for line in resp:
            if not line.startswith(b"data: "): continue
            try: j=json.loads(line[6:])
            except: continue
            if j.get("usage"): usage=j["usage"]
            ch=(j.get("choices") or [{}])[0]
            d=ch.get("delta") or {}
            if d.get("content") or d.get("reasoning_content"):
                now=time.time()
                if first is None: first=now
                last=now; chunks+=1
    out = usage.get("completion_tokens") if usage else chunks
    pt = usage.get("prompt_tokens") if usage else None
    decode = (out-1)/max(last-first,1e-3) if out and first and last and out>1 else 0.0
    return {"prompt_tokens":pt,"out":out,"ttft_s":round(first-t0,2) if first else None,
            "total_s":round(time.time()-t0,2),"decode_tok_s":round(decode,1),
            "usage":bool(usage),"chunks":chunks}

def test(target):
    unit="The quick brown fox jumps over the lazy dog near the river bank. "
    n=max(1,int(target/11))
    prompt = "Write one short paragraph about the sea. (ref %s) " % uuid.uuid4().hex[:8] + unit*n
    return stream_measure(prompt, 160)

for tgt in (4096, 32768, 100000):
    r = test(tgt)
    r["target"]=tgt
    print(r, flush=True)
