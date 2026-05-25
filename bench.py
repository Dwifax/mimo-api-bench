#!/usr/bin/env python3
"""MiMo API Benchmark - Performance testing for MiMo models."""
import os, time, json, statistics
from openai import OpenAI

client = OpenAI(api_key=os.getenv("MIMO_API_KEY"), base_url="https://api.xiaomimimo.com/v1")
MODELS = ["mimo-v2.5-pro", "mimo-v2.5", "mimo-v2-flash"]

def bench(model, n=5):
    lats, toks = [], []
    for _ in range(n):
        t = time.time()
        r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Explain quantum computing."}], max_tokens=500)
        lats.append(time.time()-t); toks.append(r.usage.completion_tokens)
    return {"model": model, "latency": round(statistics.mean(lats),2), "tps": round(statistics.mean(toks)/statistics.mean(lats),1)}

if __name__ == "__main__":
    results = [bench(m) for m in MODELS]
    for r in results: print(f"{r['model']}: {r['latency']}s, {r['tps']} tok/s")
    json.dump(results, open("results.json","w"), indent=2)
