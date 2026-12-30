import json, time, urllib.request, re
URL = "http://127.0.0.1:8888/v1/chat/completions"
han = re.compile(u"[\u4e00-\u9fff\u3400-\u4dbf]")
kana = re.compile(u"[\u3040-\u30ff]")

def ask(prompt, temp=0.0, maxtok=300):
    body = {"model": "Qwen4-35B-A3B", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": maxtok, "temperature": temp,
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=300))
    m = d["choices"][0]["message"]
    return (m.get("content") or ""), len(m.get("reasoning_content") or ""), round(time.time() - t0, 1)

tests = [
    (u"이순신 장군에 대해 두 문장으로 설명해줘", "history"),
    (u"김치 만드는 방법을 3단계로 알려줘", "kimchi"),
    (u"연세대학교와 고려대학교의 차이를 두 문장으로", "univ"),
    ("Write a python function that reverses a string.", "code"),
    (u"서울에서 부산까지 기차로 가는 방법", "train"),
]
for prompt, label in tests:
    out, rl, sec = ask(prompt)
    h = han.findall(out)
    k = kana.findall(out)
    leak = "han=%d kana=%d" % (len(h), len(k))
    if h or k:
        leak += " [" + " ".join(h[:8] + k[:3]) + "]"
    print("[%s] %ss think=%d %s" % (label, sec, rl, leak))
    print("   ", out.replace("\n", " ")[:110])
