# serve_load (cr_serve_bench_load in the private tree): steady load for the vLLM OpenAI server from real prose (CPU only;
# aiohttp + transformers from the vLLM venv). Prompts are distinct, non-overlapping slices of the corpus in
# common/corpus/ (four public-domain novels), tokenized with the Qwen3 tokenizer, cut at a per-request
# length drawn uniformly from [--in-min, --in-max] tokens (or cycled from --lens), decoded back to text and sent as raw
# text completions; max_tokens drawn uniformly from [--out-min, --out-max]; no sampling fields in the request (the
# server's defaults apply: --generation-config auto = the model's generation_config), ignore_eos off, so requests end
# by EOS or by length (finish_reason recorded per request). Slices are consecutive and never reused; if the corpus runs
# out the cursor wraps to a shifted start (logged, `pass` in the records). Keeps --conc requests in flight; stops after
# --num requests or --duration seconds or on SIGINT/SIGTERM. A sampler reads /metrics every 0.5 s (engine token
# counters, running/waiting requests, KV-cache use) into --metrics (CSV).
import asyncio, json, time, random, signal, argparse, os, sys, glob, hashlib
import numpy as np
import aiohttp

METRICS = ["vllm:generation_tokens_total", "vllm:prompt_tokens_total", "vllm:num_requests_running", "vllm:num_requests_waiting",
           "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total", "vllm:request_success_total"]
# the four novels (common/corpus/SHA256SUMS)
CORPUS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "common", "corpus")
FILES = ["les_miserables.txt", "war_and_peace.txt", "count_of_monte_cristo.txt", "moby_dick.txt"]

def parse_metrics(txt):
    out = {}
    for line in txt.splitlines():
        if line.startswith("#"): continue
        for m in METRICS:
            if line.startswith(m + "{") or line.startswith(m + " "):
                try: out[m] = out.get(m, 0.0) + float(line.rsplit(" ", 1)[1])
                except ValueError: pass
    return out

def corpus_tokens(tok_path, cache_dir):
    # whole corpus (the four files in FILES order, joined by a blank line) tokenized once; cached by content hash
    missing = [f for f in FILES if not os.path.exists(f"{CORPUS}/{f}")]
    if missing: raise SystemExit(f"corpus files missing in {CORPUS}: {missing}")
    texts = [open(f"{CORPUS}/{f}", encoding="utf-8").read() for f in FILES]
    h = hashlib.sha256(("\n\n".join(texts) + "|" + tok_path).encode()).hexdigest()[:12]
    cp = f"{cache_dir}/corpus_tokens_{h}.npy"
    if os.path.exists(cp): return np.load(cp), cp
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(tok_path)
    ids = []
    for t in texts: ids.extend(tk(t, add_special_tokens=False)["input_ids"]); ids.extend(tk("\n\n", add_special_tokens=False)["input_ids"])
    arr = np.asarray(ids, dtype=np.int32); os.makedirs(cache_dir, exist_ok=True)
    np.save(cp + ".tmp.npy", arr); os.replace(cp + ".tmp.npy", cp)
    return arr, cp

class Prompts:
    def __init__(self, a, rng):
        from transformers import AutoTokenizer
        self.tk = AutoTokenizer.from_pretrained(a.tokenizer)
        self.ids, self.cache = corpus_tokens(a.tokenizer, a.cache_dir)
        self.lens = [int(x) for x in a.lens.split(",")] if a.lens else None
        self.a, self.rng, self.pos, self.npass, self.i = a, rng, a.start_token, 0, 0
    def next(self):
        L = self.lens[self.i % len(self.lens)] if self.lens else self.rng.randint(self.a.in_min, self.a.in_max)
        self.i += 1
        if self.pos + L > self.ids.size:
            self.npass += 1; self.pos = (self.npass * 389) % 1000          # shifted start: no slice start repeats
            print(f"corpus wrapped: pass {self.npass}, start {self.pos}", flush=True)
        s = self.pos; self.pos += L
        return self.tk.decode(self.ids[s:s + L].tolist()), L, s, self.npass

async def main(a):
    rng = random.Random(a.seed)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for s in (signal.SIGINT, signal.SIGTERM): loop.add_signal_handler(s, stop.set)
    P = Prompts(a, rng)
    print(f"corpus: {P.ids.size} tokens ({P.cache}); prompts {'lens ' + a.lens if a.lens else f'{a.in_min}-{a.in_max}'} tokens, "
          f"max_tokens {a.out_min}-{a.out_max}", flush=True)
    issued = 0; t_start = time.time(); fo = open(a.out, "w")
    timeout = aiohttp.ClientTimeout(total=None, sock_read=3600)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=a.conc + 8)) as sess:
        async def sampler():
            with open(a.metrics, "w") as fm:
                fm.write("t," + ",".join(METRICS) + "\n")
                while not stop.is_set():
                    try:
                        async with sess.get(a.url + "/metrics") as r: m = parse_metrics(await r.text())
                        fm.write(f"{time.time():.3f}," + ",".join(str(m.get(k, "")) for k in METRICS) + "\n"); fm.flush()
                    except Exception: pass
                    try: await asyncio.wait_for(stop.wait(), 0.5)
                    except asyncio.TimeoutError: pass
        async def worker(wid):
            nonlocal issued
            while not stop.is_set():
                if a.num and issued >= a.num: return
                if time.time() - t_start > a.duration: stop.set(); return
                i = issued; issued += 1
                text, n_in, s0, npass = P.next()
                n_out = rng.randint(a.out_min, a.out_max)
                body = dict(model=a.model, prompt=text, max_tokens=n_out, stream=False)
                t0 = time.time(); rec = dict(i=i, worker=wid, prompt_len=n_in, corpus_start=s0, corpus_pass=npass, max_tokens=n_out, t0=t0, ok=False)
                try:
                    req = asyncio.ensure_future(sess.post(a.url + "/v1/completions", json=body))
                    done, _ = await asyncio.wait([req, asyncio.ensure_future(stop.wait())], return_when=asyncio.FIRST_COMPLETED)
                    if req not in done:
                        req.cancel(); rec["cancelled"] = True
                    else:
                        r = req.result()
                        async with r:
                            js = await r.json(content_type=None)
                        u = js.get("usage", {}) if isinstance(js, dict) else {}
                        ch = (js.get("choices") or [{}])[0] if isinstance(js, dict) else {}
                        rec.update(status=r.status, prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                                   finish_reason=ch.get("finish_reason"), ok=r.status == 200)
                        if r.status != 200: rec["error"] = str(js)[:300]
                except Exception as e:
                    rec["error"] = repr(e)[:300]
                rec["t1"] = time.time(); fo.write(json.dumps(rec) + "\n"); fo.flush()
        st = asyncio.ensure_future(sampler())
        await asyncio.gather(*[worker(w) for w in range(a.conc)])
        stop.set(); await st
    fo.close()
    print(f"load done: {issued} requests issued in {time.time() - t_start:.1f} s; corpus cursor {P.pos}, pass {P.npass}", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--model", default="m"); ap.add_argument("--conc", type=int, default=96)
    ap.add_argument("--num", type=int, default=0); ap.add_argument("--duration", type=float, default=1e9)
    ap.add_argument("--lens", default=None); ap.add_argument("--in-min", type=int, default=64); ap.add_argument("--in-max", type=int, default=768)
    ap.add_argument("--out-min", type=int, default=257); ap.add_argument("--out-max", type=int, default=1024)
    ap.add_argument("--tokenizer", required=True); ap.add_argument("--cache-dir", required=True); ap.add_argument("--start-token", type=int, default=0)
    ap.add_argument("--out", required=True); ap.add_argument("--metrics", required=True); ap.add_argument("--seed", type=int, default=0)
    asyncio.run(main(ap.parse_args()))
