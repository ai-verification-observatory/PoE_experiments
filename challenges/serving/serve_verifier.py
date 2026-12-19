# serve_verifier (cr_serve_bench_verifier in the private tree): the verifier side of serve_challenge (CPU only, Python
# standard library only, so it runs on any node with a Python 3 >= 3.8). Sends challenges (random 64-bit nonces) and pings to the responder over UDP and
# timestamps them: user-space CLOCK_REALTIME before sendto / after recvmsg, plus kernel software timestamps
# (SO_TIMESTAMPING: TX from the error queue, RX from the control message), all CLOCK_REALTIME ns.
#   python3 serve_verifier.py agent --bind ADDR --port P [--max-seconds T]   control agent: JSON-line commands
#                over TCP from the controller (serve_challenge.py): hello, run (one phase), bye, exit
#   python3 serve_verifier.py probe --host H --port P --n N                   UDP ping-pong to an echo server
#   python3 serve_verifier.py echo --port P                                   plain UDP + TCP echo server
#   python3 serve_verifier.py tcpprobe --host H --port P --n N                TCP ping-pong to the echo server
import os, sys, json, time, socket, struct, select, random, math, argparse, threading

MAGIC = 0x43525356
REQ = struct.Struct("<IIQQIIQ")                       # magic, type, seq, nonce, B, phase, t_send (40 B, = CrsReq)
REP = struct.Struct("<IIQQII6Q8I8QQ")                 # = CrsRep (184 B)
SO_TIMESTAMPING = 37
SOF_TX_SW, SOF_RX_SW, SOF_SW, SOF_OPT_TSONLY = 1 << 1, 1 << 3, 1 << 4, 1 << 11
TS_FLAGS = SOF_TX_SW | SOF_RX_SW | SOF_SW | SOF_OPT_TSONLY
MSG_ERRQUEUE = getattr(socket, "MSG_ERRQUEUE", 0x2000)
REP_FIELDS = ["magic", "type", "seq", "nonce", "B", "status", "r_rx_kernel", "r_rx_user", "r_launch0", "r_launch1", "r_seen", "r_tx"]
TS_NAMES = ["g_begin", "g_first_start", "g_last_start", "g_unused3", "g_unused4", "g_leaf", "g_end", "g_err"]

def now(): return time.clock_gettime_ns(time.CLOCK_REALTIME)

def _ts_from_anc(anc):
    for level, typ, data in anc:
        if level == socket.SOL_SOCKET and typ == SO_TIMESTAMPING and len(data) >= 16:
            sec, nsec = struct.unpack_from("<qq", data, 0)
            if sec or nsec: return sec * 1_000_000_000 + nsec
    return 0

class Client:
    def __init__(self, host, port, timeout_s=5.0):
        self.addr = (host, port); self.timeout = timeout_s
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.s.setsockopt(socket.SOL_SOCKET, SO_TIMESTAMPING, TS_FLAGS); self.kts = True
        except OSError:
            self.kts = False
        self.s.connect(self.addr)
    def _tx_ts(self, wait_s=0.005):
        if not self.kts: return 0
        t_end = time.monotonic() + wait_s
        while True:
            try:
                _, anc, _, _ = self.s.recvmsg(256, 1024, MSG_ERRQUEUE | socket.MSG_DONTWAIT)
                t = _ts_from_anc(anc)
                if t: return t
            except BlockingIOError:
                pass
            except OSError:
                return 0
            if time.monotonic() > t_end: return 0
            select.select([], [], [self.s], max(0.0, t_end - time.monotonic()))
    def _xchg(self, typ, seq, nonce, B, phase):
        # drain stale replies and stale TX timestamps
        while True:
            try: self.s.recv(4096, socket.MSG_DONTWAIT)
            except (BlockingIOError, OSError): break
        if self.kts:
            while True:
                try: self.s.recvmsg(256, 1024, MSG_ERRQUEUE | socket.MSG_DONTWAIT)
                except (BlockingIOError, OSError): break
        t_send = now()
        self.s.send(REQ.pack(MAGIC, typ, seq, nonce, B, phase, t_send))
        t_after_send = now()
        rec = dict(seq=seq, nonce=nonce, B=B, phase=phase, type=chr(typ), t_send=t_send, t_after_send=t_after_send, ok=False)
        deadline = t_send + int(self.timeout * 1e9)
        tx_k = 0
        while True:
            left = (deadline - now()) / 1e9
            if left <= 0: rec["timeout"] = True; break
            r, _, x = select.select([self.s], [], [self.s], left)
            if x and not tx_k and self.kts:
                tx_k = self._tx_ts(0.0)
            if not r: continue
            # non-blocking: a pending TX timestamp on the error queue also makes the socket "readable" (job 9518: a
            # blocking recvmsg then waited forever for a reply that never came, ignoring the timeout)
            try: data, anc, _, _ = self.s.recvmsg(4096, 1024, socket.MSG_DONTWAIT)
            except BlockingIOError:
                got = False                                  # drain the error queue so select blocks again
                while self.kts:
                    try: _, anc2, _, _ = self.s.recvmsg(256, 1024, MSG_ERRQUEUE | socket.MSG_DONTWAIT)
                    except (BlockingIOError, OSError): break
                    got = True; t2 = _ts_from_anc(anc2)
                    if t2 and not tx_k: tx_k = t2
                if not got: time.sleep(0.00005)
                continue
            except OSError as e: rec["error"] = repr(e); break
            t_recv = now()
            if len(data) < REP.size: continue
            v = REP.unpack_from(data)
            if v[0] != MAGIC or v[2] != seq: continue
            rec.update(t_recv=t_recv, rx_kernel=_ts_from_anc(anc))
            rec.update(dict(zip(REP_FIELDS[5:], v[5:12])))
            rec["resp"] = struct.pack("<8I", *v[12:20]).hex()
            rec.update(dict(zip(TS_NAMES, v[20:28]))); rec["lid"] = v[28]
            rec["ok"] = rec["status"] == 0
            break
        rec["tx_kernel"] = tx_k or self._tx_ts()
        if "t_recv" in rec:
            rec["rtt_user_ns"] = rec["t_recv"] - rec["t_send"]
            if rec["tx_kernel"] and rec["rx_kernel"]: rec["rtt_kernel_ns"] = rec["rx_kernel"] - rec["tx_kernel"]
        return rec
    def ping(self, seq, phase=0): return self._xchg(ord("P"), seq, 0, 0, phase)
    def challenge(self, seq, nonce, B, phase=0): return self._xchg(ord("C"), seq, nonce, B, phase)

def pct(v, q):
    if not v: return float("nan")
    v = sorted(v); k = (len(v) - 1) * q; f = math.floor(k); c = math.ceil(k)
    return v[f] + (v[c] - v[f]) * (k - f)

def run_phase(host, port, phase, kind, n, mean_ms, B=0, seed=None, timeout_s=5.0, **_):
    # sequential: wait an exponential time (mean mean_ms), send, wait for the reply (or timeout), repeat n times
    rng = random.Random(seed if seed is not None else (os.getpid() ^ now()))
    cl = Client(host, port, timeout_s)
    rows = []
    for i in range(n):
        time.sleep(rng.expovariate(1.0 / (mean_ms / 1000.0)))
        if kind == "ping": r = cl.ping(seq=i + 1, phase=phase)
        else: r = cl.challenge(seq=i + 1, nonce=rng.getrandbits(64), B=B, phase=phase)
        rows.append(r)
    rt = [r["rtt_user_ns"] / 1e3 for r in rows if r.get("ok")]
    rk = [r["rtt_kernel_ns"] / 1e3 for r in rows if r.get("ok") and "rtt_kernel_ns" in r]
    return dict(rows=rows, n=n, n_ok=len(rt), kernel_ts=cl.kts, rtt_median_us=pct(rt, 0.5), rtt_p99_us=pct(rt, 0.99),
                rtt_kernel_median_us=pct(rk, 0.5), host=socket.gethostname())

def agent(bind, port, max_seconds):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((bind, port)); srv.listen(4); srv.settimeout(5.0)
    t0 = time.time()
    print(f"agent on {socket.gethostname()} {bind}:{port}, python {sys.version.split()[0]}", flush=True)
    while time.time() - t0 < max_seconds:
        try: c, a = srv.accept()
        except socket.timeout: continue
        print(f"{time.strftime('%H:%M:%S')} controller {a}", flush=True)
        f = c.makefile("rwb")
        try:
            for line in f:
                d = json.loads(line)
                if d["cmd"] == "hello": r = dict(host=socket.gethostname(), python=sys.version.split()[0], time_ns=now(),
                                                 clock_res_ns=time.clock_getres(time.CLOCK_REALTIME) * 1e9)
                elif d["cmd"] == "run":
                    print(f"{time.strftime('%H:%M:%S')} phase {d.get('phase')} {d.get('kind')} B={d.get('B')} n={d.get('n')}", flush=True)
                    r = run_phase(**{k: v for k, v in d.items() if k != "cmd"})
                elif d["cmd"] in ("bye", "exit"):
                    f.write(b'{"ok": true}\n'); f.flush(); break
                else: r = dict(error="unknown command")
                f.write((json.dumps(r) + "\n").encode()); f.flush()
        except Exception as e:
            print("agent error", repr(e), flush=True)
        finally:
            c.close()
        if d.get("cmd") == "exit": break
    print(f"{time.strftime('%H:%M:%S')} agent exits", flush=True)

def echo(port, max_seconds):
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.bind(("0.0.0.0", port))
    t = socket.socket(socket.AF_INET, socket.SOCK_STREAM); t.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    t.bind(("0.0.0.0", port)); t.listen(4)
    t.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    def conn(c):
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); c.settimeout(60)
        try:
            while True:
                d = c.recv(64)
                if not d: break
                c.sendall(d)
        except OSError: pass
        c.close()
    def tcp():
        while True:
            c, _ = t.accept(); threading.Thread(target=conn, args=(c,), daemon=True).start()
    threading.Thread(target=tcp, daemon=True).start()
    t0 = time.time(); u.settimeout(1.0)
    while time.time() - t0 < max_seconds:
        try: d, a = u.recvfrom(256)
        except socket.timeout: continue
        u.sendto(d, a)

def probe(host, port, n, gap_ms, tcp=False):
    rt = []
    if tcp:
        s = socket.create_connection((host, port), timeout=5); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for i in range(n):
            t0 = now(); s.sendall(b"x" * 40); d = b""
            while len(d) < 40: d += s.recv(64)
            rt.append((now() - t0) / 1e3); time.sleep(gap_ms / 1e3)
        s.close()
    else:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.settimeout(2.0); s.connect((host, port)); lost = 0
        for i in range(n):
            t0 = now(); s.send(struct.pack("<Q", i) + b"x" * 32)
            try:
                while True:
                    d = s.recv(256)
                    if struct.unpack_from("<Q", d)[0] == i: break
                rt.append((now() - t0) / 1e3)
            except socket.timeout: lost += 1
            time.sleep(gap_ms / 1e3)
    return dict(host=socket.gethostname(), target=f"{host}:{port}", proto="tcp" if tcp else "udp", n=n, ok=len(rt),
                min_us=min(rt) if rt else None, median_us=pct(rt, 0.5), p90_us=pct(rt, 0.9), p99_us=pct(rt, 0.99),
                max_us=max(rt) if rt else None, mean_us=sum(rt) / len(rt) if rt else None, samples_us=[round(x, 2) for x in rt])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--bind", default="0.0.0.0"); ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0); ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--gap-ms", type=float, default=20.0); ap.add_argument("--max-seconds", type=float, default=3600)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "agent": agent(a.bind, a.port, a.max_seconds)
    elif a.cmd == "echo": echo(a.port, a.max_seconds)
    elif a.cmd in ("probe", "tcpprobe"):
        r = probe(a.host, a.port, a.n, a.gap_ms, tcp=a.cmd == "tcpprobe")
        s = json.dumps(r)
        if a.out: open(a.out, "w").write(s + "\n")
        print(json.dumps({k: v for k, v in r.items() if k != "samples_us"}))
    else: raise SystemExit(f"unknown {a.cmd}")
