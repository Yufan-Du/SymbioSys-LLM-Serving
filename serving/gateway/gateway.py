#!/usr/bin/env python
"""SymbioSys per-model gateway + reactive elastic-replica autoscaler (+ an optional proactive declaration hook, off in the paper).
One asyncio process.

Stack (per model m in S/M/L):
    client -> chat shim (serving/shims/chat_shim.py, thinking-off ports 861x)
           -> THIS gateway (raw vLLM-compatible API, port 832x)  -> awake replicas only (base + elastic)
Control/admin API on `control_port` (default 8370): /status, /v1/replicas, /declare (proactive), /admin/*.

Replica states: base replicas are always AWAKE (or DOWN if unreachable). Elastic replicas:
    ASLEEP -> WAKING -> AWAKE -> DRAINING -> SLEEPING -> ASLEEP      (ERROR on a failed transition)
Only AWAKE replicas receive new requests. A level-1-sleeping vLLM silently QUEUES requests,
so nothing is ever forwarded to ASLEEP/WAKING/DRAINING/SLEEPING replicas. Scale-down drains: no new requests,
wait until gateway in-flight == 0 AND a fresh /metrics scrape shows running+waiting == 0, then POST /sleep?level=1.
A drain is cancelled (back to AWAKE) if the model's up-condition fires again. Requests are never aborted.

Feasibility: elastic replicas declare their GPUs; two replicas conflict iff their GPU sets intersect
(S{6}, M{7}, L{6,7}: S+M may co-reside, L excludes both). Waking a replica whose GPUs are occupied first drains and
sleeps the occupant(s) ("evict" event), subject to `evict_policy` and the occupant's min_awake_s.

Routing: least outstanding requests among AWAKE replicas, where outstanding =
    scraped(running+waiting at last scrape) + (gateway in-flight now - gateway in-flight at that scrape)
so background load sent directly to base ports (8101/8102/8103) is accounted for.

Autoscaler policy (HPA-style, identical for every system): see up_cond / down_cond / autoscale_once / evict_check.

Every wake/sleep/evict/drain/declare is logged with timestamps and the triggering metrics to events.jsonl;
a per-model sample every `sample_s` goes to samples.jsonl (resource timeline); one line per generation request
to requests.jsonl (replica, status, latency, tokens).
"""
import argparse, asyncio, json, math, os, sys, time, uuid
from collections import deque
import aiohttp
from aiohttp import web

GEN_PATHS = {"/v1/completions", "/v1/chat/completions", "/v1/responses"}
BLOCKED_PATHS = {"/sleep", "/wake_up", "/collective_rpc", "/reset_prefix_cache", "/scale_elastic_ep"}
ROUTABLE = "AWAKE"
# Health gating (a crashed elastic replica must not stay routable). Identical for all systems. A replica is routable only if state == AWAKE AND it is healthy:
#   - elastic replicas need one successful GET /health after each wake (checked inside wake(), before AWAKE);
#   - a connection-level failure while forwarding (ClientConnectorError / OSError) marks the replica unhealthy for
#     HEALTH_UNHEALTHY_S and the request is retried ONCE on another routable replica of the pool (nothing was sent upstream);
#   - unhealthy AWAKE/DRAINING replicas are re-probed every HEALTH_PROBE_EVERY_S; an elastic replica that stays
#     unreachable for HEALTH_DEAD_S goes to ERROR (operator: fix + POST /admin/reconcile).
HEALTH_UNHEALTHY_S = 30.0
HEALTH_PROBE_EVERY_S = 5.0
HEALTH_PROBE_TIMEOUT_S = 10
HEALTH_WAKE_PROBE_S = 60.0
HEALTH_DEAD_S = 60.0
CONN_ERRORS = (aiohttp.ClientConnectorError, aiohttp.ClientOSError, ConnectionRefusedError, OSError)


def now():
    return time.time()


def iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int((t % 1) * 1000):03d}Z"


class JsonlLog:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.fh = open(path, "a", buffering=1)

    def write(self, rec):
        self.fh.write(json.dumps(rec, default=str) + "\n")


class Replica:
    def __init__(self, model, spec):
        self.model = model
        self.name = spec["name"]
        self.url = spec["url"].rstrip("/")
        self.elastic = bool(spec.get("elastic", False))
        self.gpus = set(spec.get("gpus", []))
        self.need_free_mib = spec.get("need_free_mib")  # optional nvidia-smi guard before wake
        self.state = "AWAKE" if not self.elastic else "UNKNOWN"
        self.state_since = now()
        self.awake_since = now() if not self.elastic else None
        self.inflight = 0               # gateway-dispatched generation requests in flight
        self.inflight_at_scrape = 0
        self.running = 0.0
        self.waiting = 0.0
        self.kv = None
        self.scrape_ok = False
        self.scrape_t = 0.0
        self.itl_hist = deque()         # (t, sum, count)
        self.served = 0
        self.failed = 0
        self.lock = asyncio.Lock()
        self.transition_task = None
        self.drain_reason = ""
        self.prev_ctr = None            # last cumulative vLLM counters (for the pool's monotonic aggregate)
        self.last_busy_t = now()        # last time this replica had a gateway request in flight (eviction idle rule)
        # health gating: base replicas start healthy; elastic ones must pass a /health probe after each wake
        self.healthy = not self.elastic
        self.unhealthy_until = 0.0
        self.unhealthy_since = None
        self.health_t = 0.0             # last successful probe / forward
        self.next_probe_t = 0.0
        self.health_err = None
        self.conn_failures = 0

    def est_load(self):
        return max(0.0, self.running + self.waiting + (self.inflight - self.inflight_at_scrape))

    def routable(self):
        return self.state == ROUTABLE and self.healthy and now() >= self.unhealthy_until

    def mark_unhealthy(self, err):
        t = now()
        first = self.healthy
        self.healthy = False
        self.unhealthy_until = t + HEALTH_UNHEALTHY_S
        self.next_probe_t = t + HEALTH_PROBE_EVERY_S
        self.health_err = str(err)[:300]
        if self.unhealthy_since is None:
            self.unhealthy_since = t
        return first

    def mark_healthy(self):
        was = self.healthy
        self.healthy = True
        self.unhealthy_until = 0.0
        self.unhealthy_since = None
        self.health_t = now()
        self.health_err = None
        return not was

    def set_state(self, st):
        self.state = st
        self.state_since = now()
        if st == "AWAKE" and self.awake_since is None:
            self.awake_since = now()
        if st != "AWAKE" and st != "DRAINING":
            self.awake_since = None
            if self.elastic:            # not serving: the next wake must probe again before routing
                self.healthy = False
                self.unhealthy_since = None

    def view(self):
        return {"name": self.name, "url": self.url, "elastic": self.elastic, "gpus": sorted(self.gpus),
                "state": self.state, "state_since": round(self.state_since, 3), "routable": self.routable(),
                "healthy": self.healthy, "health_err": self.health_err, "conn_failures": self.conn_failures,
                "gw_inflight": self.inflight, "running": self.running, "waiting": self.waiting, "kv_usage": self.kv,
                "est_load": round(self.est_load(), 2), "scrape_ok": self.scrape_ok, "served": self.served,
                "failed": self.failed}


COUNTERS = ["time_to_first_token_seconds_sum", "time_to_first_token_seconds_count", "inter_token_latency_seconds_sum",
            "inter_token_latency_seconds_count", "e2e_request_latency_seconds_sum", "e2e_request_latency_seconds_count",
            "generation_tokens_total", "prompt_tokens_total", "request_success_total"]


def parse_metrics(text):
    out = {"running": 0.0, "waiting": 0.0, "kv": None, "itl_sum": 0.0, "itl_count": 0.0, "ctr": {k: 0.0 for k in COUNTERS}}
    kvs = []
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        try:
            name_lbl, val = line.rsplit(" ", 1)
            v = float(val)
        except ValueError:
            continue
        name = name_lbl.split("{", 1)[0]
        if name == "vllm:num_requests_running":
            out["running"] += v
        elif name == "vllm:num_requests_waiting":
            out["waiting"] += v
        elif name == "vllm:kv_cache_usage_perc":
            kvs.append(v)
        elif name == "vllm:inter_token_latency_seconds_sum":
            out["itl_sum"] += v
        elif name == "vllm:inter_token_latency_seconds_count":
            out["itl_count"] += v
        if name[5:] in out["ctr"]:
            out["ctr"][name[5:]] += v
    if kvs:
        out["kv"] = sum(kvs) / len(kvs)
    return out


class Declaration:
    def __init__(self, model, B, horizon_s, expected_tokens, did, arrivals0, lam, src):
        self.model, self.B, self.H, self.expected_tokens, self.id = model, B, horizon_s, expected_tokens, did
        self.t0 = now()
        self.arrivals0 = arrivals0
        self.lam = lam
        self.src = src

    def term(self, arrivals_now):
        """committed term = lam * (B - m)^+ * (1 - age/H)^+   (SRV price_board committed-demand form, request units)"""
        age = now() - self.t0
        if age >= self.H:
            return 0.0
        m = arrivals_now - self.arrivals0
        return self.lam * max(self.B - m, 0.0) * (1.0 - age / self.H)


class Pool:
    """one model: its replicas + autoscaler state"""

    def __init__(self, name, spec, asc):
        self.name = name
        self.port = spec["gateway_port"]
        self.replicas = [Replica(name, r) for r in spec["replicas"]]
        self.asc = asc                       # autoscaler params for this model
        self.cond = asyncio.Condition()
        self.up_since = None
        self.down_since = None
        self.arrivals = 0
        self.decls = []
        self.last_sig = {}
        self.pending_wake = None             # replica name waiting for an eviction to finish
        self.blocked_t = 0.0                 # last evict_blocked / wake_blocked time (retry back-off)
        self.acc = {k: 0.0 for k in COUNTERS}
        self.bg_log_t = 0.0
        self.lat = deque()                   # (t_end, s_per_output_token) of completed gateway generation requests
        self.gw_hist = deque()               # v3: (t, gateway in-flight on AWAKE+DRAINING replicas), one per autoscaler tick
        self.last_scale_t = 0.0              # v3: last wake_done / sleep_done of this pool's elastic replica (scale-up cooldown)
        self.diag_t = {}                     # v3: rate-limit for diagnostic events

    def awake(self):
        return [r for r in self.replicas if r.state == ROUTABLE]

    def routable(self, exclude=()):
        return [r for r in self.replicas if r.routable() and r not in exclude]

    def pick(self, exclude=()):
        c = self.routable(exclude)
        if not c:
            return None
        return min(c, key=lambda r: (r.est_load(), r.inflight, r.elastic, r.name))


class Gateway:
    def __init__(self, cfg):
        self.cfg = cfg
        logdir = os.path.expandvars(cfg.get("log_dir") or os.path.join(os.environ.get("SYMBIOSYS_WORK", "work"), "logs", "gateway"))
        self.ev = JsonlLog(os.path.join(logdir, "events.jsonl"))
        self.samples = JsonlLog(os.path.join(logdir, "samples.jsonl"))
        self.reqlog = JsonlLog(os.path.join(logdir, "requests.jsonl"))
        a = cfg["autoscaler"]
        self.as_enabled = bool(a.get("enabled", True))
        self.poll_s = float(a.get("poll_s", 0.5))
        self.sample_s = float(cfg.get("sample_s", 1.0))
        self.evict_policy = a.get("evict_policy", "demand_v2")
        self.last_evict_t = 0.0
        self.pro = cfg.get("proactive", {})
        self.pro_enabled = bool(self.pro.get("enabled", False))
        self.pools = {m: Pool(m, spec, {**a.get("default", {}), **a.get("models", {}).get(m, {})})
                      for m, spec in cfg["models"].items()}
        self.sess = None
        self.sess_helper = None   # force_close session for non-generation helper calls (created in run())
        self.run_id = uuid.uuid4().hex[:8]

    # ------------------------------------------------------------------ helpers
    def event(self, kind, **kw):
        t = now()
        rec = {"ts": round(t, 3), "iso": iso(t), "run": self.run_id, "event": kind, **kw}
        self.ev.write(rec)
        print(json.dumps(rec, default=str), flush=True)
        return rec

    def all_elastic(self):
        return [r for p in self.pools.values() for r in p.replicas if r.elastic]

    def conflicts(self, rep):
        return [o for o in self.all_elastic() if o is not rep and o.gpus & rep.gpus]

    def occupants(self, rep):
        return [o for o in self.conflicts(rep) if o.state not in ("ASLEEP",)]

    async def http(self, method, url, timeout=10, **kw):
        async with self.sess.request(method, url, timeout=aiohttp.ClientTimeout(total=timeout), **kw) as r:
            return r.status, await r.text()

    async def is_sleeping(self, rep):
        st, txt = await self.http("GET", rep.url + "/is_sleeping", timeout=10)
        if st != 200:
            raise RuntimeError(f"is_sleeping {st} {txt[:100]}")
        return bool(json.loads(txt)["is_sleeping"])

    # ------------------------------------------------------------------ health gating
    async def probe(self, rep):
        """one GET /health; True iff 200. Never raises."""
        try:
            st, txt = await self.http("GET", rep.url + "/health", timeout=HEALTH_PROBE_TIMEOUT_S)
            if st != 200:
                raise RuntimeError(f"/health {st} {txt[:100]}")
            if rep.mark_healthy():
                self.event("replica_healthy", model=rep.model, replica=rep.name, state=rep.state)
            return True
        except Exception as e:
            rep.mark_unhealthy(repr(e)[:200])
            return False

    async def probe_until_healthy(self, rep, max_s):
        t0 = now()
        while True:
            if await self.probe(rep):
                return True
            if now() - t0 > max_s:
                return False
            await asyncio.sleep(0.5)

    def note_conn_failure(self, rep, err, path):
        rep.conn_failures += 1
        first = rep.mark_unhealthy(err)
        if first:
            self.event("replica_unhealthy", model=rep.model, replica=rep.name, state=rep.state, path=path,
                       err=str(err)[:300], unhealthy_s=HEALTH_UNHEALTHY_S)

    async def health_loop_step(self):
        """re-probe unhealthy AWAKE/DRAINING replicas; an elastic one unreachable for HEALTH_DEAD_S -> ERROR."""
        t = now()
        for p in self.pools.values():
            for r in p.replicas:
                if r.state not in ("AWAKE", "DRAINING") or r.healthy or t < r.next_probe_t:
                    continue
                r.next_probe_t = t + HEALTH_PROBE_EVERY_S
                ok = await self.probe(r)
                if ok:
                    async with p.cond:
                        p.cond.notify_all()
                elif r.elastic and r.unhealthy_since is not None and now() - r.unhealthy_since > HEALTH_DEAD_S \
                        and not self.busy(r):
                    r.set_state("ERROR")
                    r.running = r.waiting = 0.0
                    self.event("replica_dead", model=r.model, replica=r.name, err=r.health_err,
                               unreachable_s=round(now() - r.unhealthy_since, 1) if r.unhealthy_since else None)

    async def gpu_free_mib(self, gpus):
        try:
            p = await asyncio.create_subprocess_exec(
                "nvidia-smi", "-i", ",".join(str(g) for g in sorted(gpus)), "--query-gpu=index,memory.free",
                "--format=csv,noheader,nounits", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
            out, _ = await asyncio.wait_for(p.communicate(), 10)
            return {int(a): int(b) for a, b in (l.split(",") for l in out.decode().strip().splitlines())}
        except Exception as e:  # guard is best-effort; never block a wake on a broken nvidia-smi
            return {"error": repr(e)[:100]}

    # ------------------------------------------------------------------ metrics
    async def scrape(self, rep):
        try:
            st, txt = await self.http("GET", rep.url + "/metrics", timeout=3)
            if st != 200:
                raise RuntimeError(st)
            m = parse_metrics(txt)
            rep.running, rep.waiting, rep.kv = m["running"], m["waiting"], m["kv"]
            pool = self.pools[rep.model]
            if rep.prev_ctr is not None:
                for k, v in m["ctr"].items():
                    pool.acc[k] += max(0.0, v - rep.prev_ctr.get(k, v))
            rep.prev_ctr = m["ctr"]
            rep.inflight_at_scrape = rep.inflight
            rep.scrape_ok = True
            rep.scrape_t = now()
            rep.itl_hist.append((rep.scrape_t, m["itl_sum"], m["itl_count"]))
            win = float(self.cfg["autoscaler"].get("itl_window_s", 10))
            while len(rep.itl_hist) > 2 and rep.itl_hist[1][0] < rep.scrape_t - win:
                rep.itl_hist.popleft()
            if not rep.elastic and rep.state == "DOWN":
                rep.set_state("AWAKE")
                self.event("base_up", model=rep.model, replica=rep.name)
        except Exception as e:
            rep.scrape_ok = False
            if not rep.elastic and rep.state == "AWAKE" and now() - rep.scrape_t > 15:
                rep.set_state("DOWN")
                self.event("base_down", model=rep.model, replica=rep.name, err=repr(e)[:200])
            if rep.elastic and rep.state in ("AWAKE", "DRAINING") and rep.healthy and now() - rep.scrape_t > 15 \
                    and isinstance(e, CONN_ERRORS):
                self.note_conn_failure(rep, repr(e)[:200], "/metrics")

    def signals(self, pool):
        aw = [r for r in pool.replicas if r.state in ("AWAKE", "DRAINING")]
        n_aw = len(pool.awake())
        total = sum(r.running + r.waiting for r in aw)
        gw_load = sum(r.inflight for r in aw)
        bg_load = sum(max(0.0, r.running + r.waiting - r.inflight_at_scrape) for r in aw)
        waiting = sum(r.waiting for r in aw)
        ds = dc = 0.0
        for r in aw:
            if len(r.itl_hist) >= 2:
                ds += r.itl_hist[-1][1] - r.itl_hist[0][1]
                dc += r.itl_hist[-1][2] - r.itl_hist[0][2]
        idle = pool.asc.get("idle_itl_s")
        itl = ds / dc if dc >= pool.asc.get("itl_min_tokens", 200) else None
        itl_ratio = (itl / idle) if (itl is not None and idle) else None
        pool.decls = [d for d in pool.decls if now() - d.t0 < d.H]
        declared = sum(d.term(pool.arrivals) for d in pool.decls) if self.pro_enabled else 0.0
        # gateway-observed, token-normalised latency of routed requests (median s/output-token over lat_window_s)
        win = float(pool.asc.get("lat_window_s", 60))
        while pool.lat and pool.lat[0][0] < now() - win:
            pool.lat.popleft()
        lv = sorted(x for _, x in pool.lat)
        lat_spt = lv[len(lv) // 2] if len(lv) >= int(pool.asc.get("lat_min_samples", 3)) else None
        ref = pool.asc.get("idle_s_per_tok")
        lat_ratio = (lat_spt / ref) if (lat_spt is not None and ref) else None
        # v3: sustained gateway demand = mean gateway in-flight over demand_window_s (sampled every autoscaler tick)
        dwin = float(pool.asc.get("demand_window_s", 60))
        hv = [x for t_, x in pool.gw_hist if t_ >= now() - dwin]
        gw_mean = (sum(hv) / len(hv)) if hv else float(gw_load)
        score = gw_mean * max(1.0, lat_ratio or 1.0)
        return {"gw_mean": round(gw_mean, 3), "gw_mean_per_replica": round(gw_mean / max(n_aw, 1), 3),
                "score": round(score, 3), "n_awake": n_aw, "total_load": total, "waiting": waiting, "gw_load": gw_load, "bg_load": bg_load,
                "gw_per_replica": gw_load / max(n_aw, 1),
                "gw_projected_per_replica": (gw_load + declared) / max(n_aw, 1),
                "gw_down_projected": gw_load / (n_aw - 1) if n_aw > 1 else math.inf,
                "lat_s_per_tok": lat_spt, "lat_ratio": lat_ratio, "n_lat": len(lv),
                "bg_only": gw_load == 0 and total > 0,
                "load_per_replica": total / max(n_aw, 1),
                "projected_per_replica": (total + declared) / max(n_aw, 1),
                "down_projected_per_replica": total / (n_aw - 1) if n_aw > 1 else math.inf,
                "itl_s": itl, "itl_ratio": itl_ratio, "declared": round(declared, 3),
                "states": {r.name: r.state for r in pool.replicas}}

    def up_cond(self, pool, s, use_declared=False):
        """Scale-up/down policy (HPA-style, identical for every system).
        reactive: mean gateway in-flight over demand_window_s (60 s) per awake replica >= up.gw_floor_per_replica
        AND median gateway s/output-token over lat_window_s (60 s) >= up.lat_ratio (3.0) x idle_s_per_tok;
        the caller additionally requires this to hold for hold_s (30 s) and up_cooldown_s (60 s) since the pool's last
        scale event. Base gauges (BG) never enter. The proactive branch (use_declared) is the unchanged v2 rule."""
        if not use_declared:
            up = pool.asc["up"]
            floor = up.get("gw_floor_per_replica", up["gw_per_replica"])
            if s["gw_mean_per_replica"] < floor:
                return []
            why = [f"gw_mean_per_replica={s['gw_mean_per_replica']:.2f}>={floor}"]
            lr = up.get("lat_ratio")
            if s["lat_ratio"] is None:
                if not pool.asc.get("up_if_no_latency_sample", False):
                    return []
                why.append("lat_ratio=n/a")
            elif s["lat_ratio"] >= lr:
                why.append(f"lat_ratio={s['lat_ratio']:.2f}>={lr}")
            else:
                return []
            return why
        return self.up_cond_v2(pool, s, use_declared)

    def up_cond_v2(self, pool, s, use_declared=False):
        """Previous policy, kept for the suppressed-trigger log only: scale-up only on demand the pool can serve, i.e. gateway-routed requests.
        reactive: gw in-flight per awake replica >= up.gw_per_replica AND gateway-observed s/output-token >= up.lat_ratio
        x idle reference (no latency sample -> up_if_no_latency_sample). Base gauges (which include BG) never trigger.
        proactive: (gw in-flight + declared term) per awake replica >= up.gw_per_replica (no latency gate: it is ahead of load)."""
        up = pool.asc["up"]
        why = []
        key = "gw_projected_per_replica" if use_declared else "gw_per_replica"
        if s[key] < up["gw_per_replica"]:
            return []
        why.append(f"{key}={s[key]:.1f}>={up['gw_per_replica']}")
        if use_declared:
            return why
        lr = up.get("lat_ratio")
        if lr is not None:
            if s["lat_ratio"] is None:
                if not pool.asc.get("up_if_no_latency_sample", False):
                    return []
                why.append("lat_ratio=n/a")
            elif s["lat_ratio"] >= lr:
                why.append(f"lat_ratio={s['lat_ratio']:.2f}>={lr}")
            else:
                return []
        return why

    def legacy_up_cond(self, pool, s):
        """v1 rule on base-inclusive gauges; evaluated only for logging (legacy_trigger_suppressed)."""
        up = pool.asc.get("legacy_up") or {}
        why = []
        if up.get("load_per_replica") is not None and s["load_per_replica"] >= up["load_per_replica"]:
            why.append(f"load_per_replica>={up['load_per_replica']}")
        if up.get("waiting") is not None and s["waiting"] >= up["waiting"]:
            why.append(f"waiting>={up['waiting']}")
        if up.get("itl_ratio") is not None and s["itl_ratio"] is not None and s["itl_ratio"] >= up["itl_ratio"]:
            why.append(f"itl_ratio>={up['itl_ratio']}")
        return why

    def down_cond(self, pool, s):
        """v3: mean gateway in-flight over demand_window_s per awake replica <= down.gw_per_replica (1.0), no live
        declaration. The caller requires it for down_hold_s (60 s) and the replica awake >= min_awake_s (180 s)."""
        if s["declared"] > 0:
            return False
        return s["gw_mean_per_replica"] <= pool.asc["down"]["gw_per_replica"]

    def diag(self, pool, key, kind, every=30.0, **kw):
        t = now()
        if t - pool.diag_t.get(key, 0.0) >= every:
            pool.diag_t[key] = t
            self.event(kind, model=pool.name, **kw)

    # ------------------------------------------------------------------ transitions
    async def wake(self, rep, reason, sig):
        pool = self.pools[rep.model]
        async with rep.lock:
            if rep.state != "ASLEEP":
                return False
            occ = self.occupants(rep)
            if occ:
                self.event("wake_blocked_infeasible", model=rep.model, replica=rep.name,
                           occupants=[(o.name, o.state) for o in occ], reason=reason)
                return False
            rep.set_state("WAKING")
            t0 = now()
            guard = await self.gpu_free_mib(rep.gpus) if rep.need_free_mib else None
            if guard and "error" not in guard and min(guard.values()) < rep.need_free_mib:
                rep.set_state("ASLEEP")
                self.event("wake_refused_mem_guard", model=rep.model, replica=rep.name, free_mib=guard,
                           need_mib=rep.need_free_mib, reason=reason)
                return False
            self.event("wake_start", model=rep.model, replica=rep.name, reason=reason, signals=sig, gpu_free_mib=guard)
            try:
                st, txt = await self.http("POST", rep.url + "/wake_up", timeout=180)
                if st != 200:
                    raise RuntimeError(f"wake_up {st} {txt[:200]}")
                t1 = now()
                while await self.is_sleeping(rep):
                    if now() - t1 > 60:
                        raise RuntimeError("is_sleeping still true 60 s after wake_up")
                    await asyncio.sleep(0.05)
                if not await self.probe_until_healthy(rep, HEALTH_WAKE_PROBE_S):   # health gate before AWAKE
                    raise RuntimeError(f"/health not OK {HEALTH_WAKE_PROBE_S:.0f} s after wake_up: {rep.health_err}")
                await self.scrape(rep)
                rep.set_state("AWAKE")
                rep.awake_since = now()
                pool.up_since = None   # a further scale-up needs a fresh hold
                pool.last_scale_t = now()
                self.event("wake_done", model=rep.model, replica=rep.name, t_wake_s=round(now() - t0, 3), reason=reason)
            except Exception as e:
                rep.set_state("ERROR")
                self.event("wake_error", model=rep.model, replica=rep.name, err=repr(e)[:300])
                return False
        async with pool.cond:
            pool.cond.notify_all()
        return True

    async def drain_and_sleep(self, rep, reason, sig):
        """state AWAKE -> DRAINING -> SLEEPING -> ASLEEP. Returns True if asleep at the end."""
        pool = self.pools[rep.model]
        async with rep.lock:
            if rep.state != "AWAKE":
                return rep.state == "ASLEEP"
            rep.set_state("DRAINING")
            rep.drain_reason = reason
            t0 = now()
            self.event("drain_start", model=rep.model, replica=rep.name, reason=reason, signals=sig,
                       gw_inflight=rep.inflight, running=rep.running, waiting=rep.waiting)
            drain_timeout = float(self.cfg["autoscaler"].get("drain_log_every_s", 60))
            last_log = now()
            while True:
                if rep.state != "DRAINING":   # cancelled by autoscaler
                    self.event("drain_cancelled", model=rep.model, replica=rep.name, after_s=round(now() - t0, 3))
                    return False
                if rep.inflight == 0:
                    await self.scrape(rep)
                    if rep.scrape_ok and rep.running + rep.waiting == 0 and rep.inflight == 0:
                        break
                if now() - last_log > drain_timeout:
                    last_log = now()
                    self.event("drain_waiting", model=rep.model, replica=rep.name, after_s=round(now() - t0, 3),
                               gw_inflight=rep.inflight, running=rep.running, waiting=rep.waiting)
                await asyncio.sleep(0.2)
            rep.set_state("SLEEPING")
            t1 = now()
            try:
                st, txt = await self.http("POST", rep.url + "/sleep?level=1", timeout=300)
                if st != 200:
                    raise RuntimeError(f"sleep {st} {txt[:200]}")
                t2 = now()
                while not await self.is_sleeping(rep):
                    if now() - t2 > 120:
                        raise RuntimeError("is_sleeping still false 120 s after /sleep")
                    await asyncio.sleep(0.1)
                rep.set_state("ASLEEP")
                rep.running = rep.waiting = 0.0
                pool.last_scale_t = now()
                self.event("sleep_done", model=rep.model, replica=rep.name, drain_s=round(t1 - t0, 3),
                           t_sleep_s=round(now() - t1, 3), reason=reason)
                return True
            except Exception as e:
                rep.set_state("ERROR")
                self.event("sleep_error", model=rep.model, replica=rep.name, err=repr(e)[:300])
                return False

    def evict_check(self, rep, force=False):
        """v3 eviction rule (only to wake an infeasible elastic replica). Synchronous so the autoscaler knows the outcome
        in the same tick. Challenger score = its pool's score; incumbent score = sum of the occupants' pools' scores, where
        score = mean gateway in-flight (demand_window_s) x max(1, lat_ratio). Every AWAKE occupant must be awake
        >= its min_awake_s; >= evict_cooldown_s since the last eviction; challenger >= evict_score_ratio x incumbent."""
        occ = self.occupants(rep)
        a = self.cfg["autoscaler"]
        t = now()
        ch = self.pools[rep.model].last_sig or self.signals(self.pools[rep.model])
        inc_pools = sorted({o.model for o in occ})
        inc_score = sum((self.pools[m].last_sig or self.signals(self.pools[m])).get("score", 0.0) for m in inc_pools)
        ratio = float(a.get("evict_score_ratio", 2.0))
        cool = float(a.get("evict_cooldown_s", 120))
        since_evict = t - self.last_evict_t
        fails, occ_info = [], []
        for o in occ:
            op = self.pools[o.model]
            awake_for = t - (o.awake_since or t)
            min_aw = float(op.asc.get("min_awake_s", 180))
            occ_info.append(dict(occupant=o.name, state=o.state, awake_s=round(awake_for, 1), min_awake_s=min_aw,
                                 gw_inflight=o.inflight))
            if o.state in ("WAKING", "ERROR", "UNKNOWN"):
                fails.append(f"occupant_{o.state}:{o.name}")
            elif not force and o.state == "AWAKE" and awake_for < min_aw:
                fails.append(f"min_awake:{o.name}")
        if not force and any(o.state == "AWAKE" for o in occ):
            if since_evict < cool:
                fails.append("evict_cooldown")
            if ch.get("score", 0.0) < ratio * inc_score:
                fails.append("score_ratio")
        inputs = dict(occupants=occ_info, challenger_score=ch.get("score"), challenger_gw_mean=ch.get("gw_mean"),
                      challenger_lat_ratio=ch.get("lat_ratio"), incumbent_pools=inc_pools, incumbent_score=round(inc_score, 3),
                      evict_score_ratio=ratio, since_last_evict_s=round(since_evict, 1), evict_cooldown_s=cool, forced=force)
        return (not fails), fails, inputs

    async def wake_with_eviction(self, rep, reason, sig, force=False, prechecked=None):
        """Make rep feasible (evict occupants per evict_check), then wake. Runs as a background task."""
        occ = self.occupants(rep)
        if occ:
            ok, fails, inputs = prechecked if prechecked is not None else self.evict_check(rep, force)
            if not ok:
                self.pools[rep.model].blocked_t = now()
                self.event("evict_blocked", model=rep.model, replica=rep.name, fails=fails, reason=reason, **inputs)
                return False
            self.event("evict_check_ok", model=rep.model, replica=rep.name, reason=reason, **inputs)
            self.last_evict_t = now()
            self.event("evict", model=rep.model, replica=rep.name, occupants=[o.name for o in occ], reason=reason,
                       forced=force, signals=sig)
            self.pools[rep.model].pending_wake = rep.name
            try:
                res = await asyncio.gather(*[self.drain_and_sleep(o, f"evict_for:{rep.name}", self.signals(self.pools[o.model]))
                                             if o.state == "AWAKE" else self._wait_asleep(o) for o in occ])
            finally:
                self.pools[rep.model].pending_wake = None
            if not all(res):
                self.event("evict_failed", model=rep.model, replica=rep.name, occupants=[o.name for o in occ])
                return False
        return await self.wake(rep, reason, sig)

    async def _wait_asleep(self, o):
        while o.state == "DRAINING" or o.state == "SLEEPING":
            await asyncio.sleep(0.2)
        return o.state == "ASLEEP"

    def busy(self, rep):
        return rep.transition_task is not None and not rep.transition_task.done()

    def spawn(self, rep, coro):
        rep.transition_task = asyncio.create_task(coro)

    # ------------------------------------------------------------------ autoscaler loop
    def try_scale_up(self, pool, s, why, reason_kind, claimed=None):
        """returns the GPU set claimed by a started wake (or {"drain_cancel"} / set() for a cancelled drain), None if nothing started"""
        # a drain of this model in progress? cancel it instead of waking another replica
        for r in pool.replicas:
            if r.elastic and r.state == "DRAINING" and not r.drain_reason.startswith("evict_for"):
                r.set_state("AWAKE")
                self.event("drain_cancel_request", model=pool.name, replica=r.name, why=why, signals=s,
                           drain_reason=r.drain_reason)
                return set(r.gpus)
        if any(r.elastic and r.state in ("WAKING",) for r in pool.replicas) or pool.pending_wake:
            return None
        if now() - pool.blocked_t < float(self.cfg["autoscaler"].get("blocked_retry_s", 5)):
            return None
        cands = [r for r in pool.replicas if r.elastic and r.state == "ASLEEP" and not self.busy(r)]
        if not cands:
            return None
        # prefer a feasible one
        cands.sort(key=lambda r: (len(self.occupants(r)), r.name))
        rep = cands[0]
        if claimed is not None and rep.gpus & claimed:
            self.diag(pool, "deferred", "up_deferred_priority", every=30.0, replica=rep.name, why=why,
                      score=s.get("score"), claimed_gpus=sorted(claimed))
            return None
        pre = None
        if self.occupants(rep) and reason_kind == "reactive":
            pre = self.evict_check(rep)
            if not pre[0]:
                pool.blocked_t = now()
                self.event("evict_blocked", model=pool.name, replica=rep.name, fails=pre[1],
                           reason=f"{reason_kind}:{'|'.join(why)}", **pre[2])
                return None
        self.spawn(rep, self.wake_with_eviction(rep, f"{reason_kind}:{'|'.join(why)}", s, prechecked=pre))
        return set(rep.gpus)

    async def autoscale_once(self):
        """POLICY v3 (HPA-style; identical for every system). Per pool: sample gateway in-flight, compute signals.
        Up: up_cond held for hold_s, and >= up_cooldown_s since the pool's last scale event (a pending drain is cancelled
        instead, no cooldown). Pools that want to scale up are served in descending score order; a pool whose target
        GPUs overlap a higher-score pool's started wake this tick is deferred. Down: down_cond held for down_hold_s and
        the replica awake >= min_awake_s, one elastic replica at a time."""
        t = now()
        wants = []
        for pool in self.pools.values():
            pool.gw_hist.append((t, sum(r.inflight for r in pool.replicas if r.state in ("AWAKE", "DRAINING"))))
            dwin = float(pool.asc.get("demand_window_s", 60))
            while pool.gw_hist and pool.gw_hist[0][0] < t - dwin:
                pool.gw_hist.popleft()
            s = self.signals(pool)
            pool.last_sig = s
            if not self.as_enabled:
                continue
            hold = float(pool.asc.get("hold_s", 30))
            why = self.up_cond(pool, s)
            # proactive (off by default): declared term skips the reactive hold
            pwhy = self.up_cond(pool, s, use_declared=True) if (self.pro_enabled and s["declared"] > 0) else []
            if why:
                pool.up_since = pool.up_since or t
            else:
                pool.up_since = None
            if pwhy and not why:
                self.try_scale_up(pool, s, pwhy, "proactive")
            elif why and t - pool.up_since >= hold:
                wants.append((s["score"], pool, s, why + [f"hold>={hold}s"]))
            if not why:
                lw = self.legacy_up_cond(pool, s)
                if lw and t - pool.bg_log_t >= float(self.cfg["autoscaler"].get("bg_log_every_s", 30)):
                    pool.bg_log_t = t
                    self.event("legacy_trigger_suppressed", model=pool.name, legacy_why=lw, bg_only=s["bg_only"], signals=s)
            # scale-down: one elastic replica at a time
            down_hold = float(pool.asc.get("down_hold_s", pool.asc.get("cooldown_s", 60)))
            awake_el = [r for r in pool.replicas if r.elastic and r.state == "AWAKE" and not self.busy(r)]
            if awake_el and not why and self.down_cond(pool, s):
                pool.down_since = pool.down_since or t
                if t - pool.down_since >= down_hold:
                    min_aw = float(pool.asc.get("min_awake_s", 180))
                    elig = [r for r in awake_el if t - (r.awake_since or t) >= min_aw]
                    if elig:
                        rep = min(elig, key=lambda r: r.est_load())
                        self.spawn(rep, self.drain_and_sleep(rep, f"reactive_down:gw_mean_per_replica<="
                                                                  f"{pool.asc['down']['gw_per_replica']} for>={down_hold}s", s))
                        pool.down_since = None
            else:
                pool.down_since = None
        # priority: highest score (sustained gateway demand x slowdown) first
        claimed = set()
        for score, pool, s, why in sorted(wants, key=lambda x: -x[0]):
            draining = any(r.elastic and r.state == "DRAINING" and not r.drain_reason.startswith("evict_for") for r in pool.replicas)
            ucool = float(pool.asc.get("up_cooldown_s", 60))
            if not draining and t - pool.last_scale_t < ucool:
                if any(r.elastic and r.state == "ASLEEP" for r in pool.replicas):
                    self.diag(pool, "ucool", "up_cooldown", every=30.0, since_last_scale_s=round(t - pool.last_scale_t, 1),
                              up_cooldown_s=ucool, why=why)
                continue
            g = self.try_scale_up(pool, s, why, "reactive", claimed=claimed)
            if g:
                claimed |= g

    async def control_loop(self):
        last_sample = 0.0
        while True:
            reps = [r for p in self.pools.values() for r in p.replicas if r.state in ("AWAKE", "DRAINING", "DOWN")]
            await asyncio.gather(*[self.scrape(r) for r in reps])
            try:
                await self.health_loop_step()
            except Exception as e:
                self.event("health_loop_error", err=repr(e)[:300])
            for p in self.pools.values():   # wake any request held for a pool with no awake replica
                async with p.cond:
                    p.cond.notify_all()
            try:
                await self.autoscale_once()
            except Exception as e:
                self.event("autoscaler_error", err=repr(e)[:300])
            if now() - last_sample >= self.sample_s:
                last_sample = now()
                self.samples.write({"ts": round(last_sample, 3), "iso": iso(last_sample), "run": self.run_id,
                                    "autoscaler": self.as_enabled, "proactive": self.pro_enabled,
                                    "pools": {m: {**p.last_sig, "replicas": {r.name: {
                                        "state": r.state, "gw_inflight": r.inflight, "running": r.running,
                                        "waiting": r.waiting, "kv": r.kv} for r in p.replicas}}
                                        for m, p in self.pools.items()}})
            await asyncio.sleep(self.poll_s)

    # ------------------------------------------------------------------ startup reconcile
    async def reconcile(self):
        for rep in self.all_elastic():
            try:
                sl = await self.is_sleeping(rep)
                rep.set_state("ASLEEP" if sl else "AWAKE")
                if not sl:
                    rep.awake_since = now()
                    await self.probe(rep)          # awake at startup: routable only once /health answers
            except Exception as e:
                rep.set_state("ERROR")
                self.event("reconcile_error", replica=rep.name, err=repr(e)[:200])
        # conflicting awake replicas at startup -> mark the later ones ERROR (operator must fix)
        aw = [r for r in self.all_elastic() if r.state == "AWAKE"]
        for i, r in enumerate(aw):
            for o in aw[:i]:
                if o.gpus & r.gpus and o.state == "AWAKE":
                    r.set_state("ERROR")
                    self.event("reconcile_conflict", replica=r.name, conflicts_with=o.name)
        for p in self.pools.values():
            for r in p.replicas:
                if not r.elastic:
                    await self.scrape(r)
        self.event("startup", config=self.cfg, states={r.name: r.state for p in self.pools.values() for r in p.replicas})

    # ------------------------------------------------------------------ data plane
    def make_pool_app(self, pool):
        async def handler(req):
            path = req.path
            if path in BLOCKED_PATHS or path.startswith("/is_sleeping"):
                return web.json_response({"error": f"{path} is not exposed by the gateway"}, status=403)
            if path == "/metrics":
                return web.Response(text=self.pool_metrics(pool, req.query.get("view", "sum")), content_type="text/plain")
            if path == "/v1/replicas":
                return web.json_response(self.replicas_view(pool.name))
            data = await req.read()
            gen = req.method == "POST" and path in GEN_PATHS
            t_arr = now()
            rep = pool.pick()
            if rep is None:
                hold_to = float(self.cfg.get("hold_timeout_s", 900))
                async with pool.cond:
                    try:
                        await asyncio.wait_for(pool.cond.wait_for(lambda: pool.pick() is not None), hold_to)
                    except asyncio.TimeoutError:
                        return web.json_response({"error": "no awake replica"}, status=503)
                rep = pool.pick()
            hdrs = {k: v for k, v in req.headers.items() if k.lower() not in ("host", "content-length", "transfer-encoding")}
            if gen:
                pool.arrivals += 1
            tried = []
            while True:
                resp, retry = await self.forward(req, pool, rep, path, gen, data, hdrs, t_arr, len(tried))
                if resp is not None:
                    return resp
                tried.append(rep)
                if not gen and retry and len(tried) == 1:   # helper call: one same-replica retry on a fresh connection, no health event
                    self.event("helper_retry_same", model=pool.name, path=path, replica=rep.name, err=str(retry)[:200])
                    continue
                nxt = pool.pick(exclude=tried) if retry and len(tried) == (1 if gen else 2) else None
                if nxt is None:
                    return web.json_response({"error": f"gateway upstream error: {retry}"}, status=502)
                self.event("retry_on_healthy", model=pool.name, path=path, failed=rep.name, retry_on=nxt.name,
                           err=str(retry)[:200])
                rep = nxt
        app = web.Application(client_max_size=512 * 1024 ** 2)
        app.router.add_route("*", "/{tail:.*}", handler)
        return app

    async def forward(self, req, pool, rep, path, gen, data, hdrs, t_arr, attempt):
        """forward one request to `rep`. Returns (response, None) when a response (any status) was produced, or
        (None, err) on a connection-level failure before anything reached the replica (caller may retry once)."""
        if gen:
            rep.inflight += 1
            rep.last_busy_t = now()
        status, n_bytes, usage, err, finish = None, 0, None, None, None
        resp = None
        conn_err = None
        try:
            sess = self.sess if gen else self.sess_helper   # helper calls: force_close session
            async with sess.request(req.method, rep.url + req.path_qs, data=data or None, headers=hdrs,
                                    timeout=aiohttp.ClientTimeout(total=None)) as r:
                status = r.status
                ctype = r.headers.get("Content-Type", "application/json")
                if "text/event-stream" in ctype:
                    resp = web.StreamResponse(status=r.status, headers={"Content-Type": ctype, "Cache-Control": "no-cache",
                                                                        "X-Gateway-Replica": rep.name})
                    await resp.prepare(req)
                    async for chunk in r.content.iter_any():
                        n_bytes += len(chunk)
                        await resp.write(chunk)
                    await resp.write_eof()
                else:
                    body = await r.read()
                    n_bytes = len(body)
                    if gen and status == 200:
                        try:
                            j = json.loads(body)
                            usage = j.get("usage")
                            finish = [c.get("finish_reason") for c in j.get("choices", [])]
                        except Exception:
                            pass
                    resp = web.Response(status=r.status, body=body, headers={"Content-Type": ctype,
                                                                             "X-Gateway-Replica": rep.name})
            return resp, None
        except asyncio.CancelledError:
            err = "client_cancelled"
            raise
        except CONN_ERRORS as e:
            err = repr(e)[:300]
            if status is None and resp is None:          # nothing reached the replica -> mark + let caller retry
                if gen:
                    self.note_conn_failure(rep, err, path)
                else:   # helper-call connection errors are NOT replica health events (logged; caller retries same replica once)
                    self.event("helper_conn_error", model=rep.model, replica=rep.name, path=path, err=err[:200], attempt=attempt)
                conn_err = err
                return None, err
            return web.json_response({"error": f"gateway upstream error: {err}"}, status=502), None
        except Exception as e:
            err = repr(e)[:300]
            return web.json_response({"error": f"gateway upstream error: {err}"}, status=502), None
        finally:
            if gen:
                rep.inflight -= 1
                rep.last_busy_t = now()
                ok = status == 200 and err is None
                ct = (usage or {}).get("completion_tokens") or 0
                if ok and ct >= int(pool.asc.get("lat_min_tokens", 64)):
                    pool.lat.append((now(), (now() - t_arr) / ct))
                rep.served += ok
                rep.failed += (not ok)
                t_end = now()
                rec = {"ts": round(t_arr, 3), "end": round(t_end, 3), "lat_s": round(t_end - t_arr, 3),
                       "model": pool.name, "replica": rep.name, "path": path, "status": status,
                       "err": err, "usage": usage, "finish": finish, "bytes": n_bytes}
                if attempt:
                    rec["attempt"] = attempt
                if conn_err is not None:
                    rec["retryable"] = True
                self.reqlog.write(rec)
            elif conn_err is not None:   # non-generation helper calls (/tokenize ...) failing on a dead replica are logged too
                self.reqlog.write({"ts": round(t_arr, 3), "end": round(now(), 3), "model": pool.name, "replica": rep.name,
                                   "path": path, "status": None, "err": conn_err, "attempt": attempt, "retryable": True})

    def pool_metrics(self, pool, view="sum"):
        """view=sum (default): running/waiting summed over AWAKE replicas, kv mean (what a URL-list consumer summed before).
        view=next: running/waiting/kv of the replica the next request would be routed to (an 'instance' view for
        per-instance routers). Latency/token counters are the pool's monotonic aggregate in both views."""
        aw = pool.awake()
        lbl = f'{{engine="0",model_name="{pool.name}"}}'
        if view == "next":
            nx = pool.pick()
            run, wt, kv = (nx.running, nx.waiting, nx.kv or 0) if nx else (0, 0, 0)
        else:
            run, wt = sum(r.running for r in aw), sum(r.waiting for r in aw)
            kv = (sum(r.kv or 0 for r in aw) / len(aw)) if aw else 0
        lines = [f'vllm:num_requests_running{lbl} {run}', f'vllm:num_requests_waiting{lbl} {wt}',
                 f'vllm:kv_cache_usage_perc{lbl} {kv}'] + [f'vllm:{k}{lbl} {v:.6f}' for k, v in pool.acc.items()] + [
                 f'gateway_awake_replicas{{model_name="{pool.name}"}} {len(aw)}',
                 f'gateway_inflight{{model_name="{pool.name}"}} {sum(r.inflight for r in pool.replicas)}']
        return "\n".join(lines) + "\n"

    def replicas_view(self, model=None):
        return {m: {"awake": len(p.awake()), "replicas": [r.view() for r in p.replicas], "signals": p.last_sig,
                    "up_since": p.up_since, "down_since": p.down_since}
                for m, p in self.pools.items() if model is None or m == model}

    # ------------------------------------------------------------------ control plane
    def make_control_app(self):
        routes = web.RouteTableDef()

        @routes.get("/status")
        @routes.get("/v1/replicas")
        async def status(req):
            return web.json_response({"run": self.run_id, "autoscaler": self.as_enabled, "proactive": self.pro_enabled,
                                      "evict_policy": self.evict_policy, "pools": self.replicas_view(),
                                      "thresholds": {m: p.asc for m, p in self.pools.items()}})

        @routes.post("/declare")
        async def declare(req):
            """proactive fan-out declaration (fork+JSON): {model, n_parallel, expected_tokens, [horizon_s], [id]}.
            Fails closed: malformed -> 400, nothing applied. Always logged; applied only if proactive is enabled."""
            try:
                b = await req.json()
                model = b["model"]
                B = float(b["n_parallel"])
                et = float(b.get("expected_tokens") or 0)
                if model not in self.pools or not math.isfinite(B) or B <= 0 or not math.isfinite(et) or et < 0:
                    raise ValueError("bad model/n_parallel/expected_tokens")
                pool = self.pools[model]
                H = b.get("horizon_s")
                if H is None:
                    tps = float(pool.asc.get("idle_tok_s_per_req", 100))
                    H = et / tps + float(self.pro.get("horizon_pad_s", 10)) if et > 0 else float(self.pro.get("default_horizon_s", 60))
                H = min(max(float(H), float(self.pro.get("min_horizon_s", 5))), float(self.pro.get("max_horizon_s", 600)))
            except Exception as e:
                self.event("declare_rejected", body=str(await req.text())[:500], err=repr(e)[:200])
                return web.json_response({"accepted": False, "error": repr(e)[:200]}, status=400)
            did = str(b.get("id") or uuid.uuid4().hex[:12])
            lam = float(self.pro.get("lambda", 1.0))
            applied = self.pro_enabled
            if applied:
                d = Declaration(model, B, H, et, did, pool.arrivals, lam, b.get("source"))
                pool.decls.append(d)
            s = self.signals(pool)
            self.event("declare", model=model, n_parallel=B, expected_tokens=et, horizon_s=round(H, 2), id=did,
                       applied=applied, lam=lam, signals=s)
            woke = False
            if applied:   # "law V": evaluate immediately at announce time, do not wait for the next poll
                pwhy = self.up_cond(pool, s, use_declared=True)
                if pwhy:
                    woke = bool(self.try_scale_up(pool, s, pwhy, "proactive"))
            return web.json_response({"accepted": applied, "id": did, "horizon_s": H, "declared_term": s["declared"],
                                      "projected_per_replica": s["projected_per_replica"], "scale_up_started": woke})

        @routes.post("/admin/autoscaler")
        async def admin_as(req):
            self.as_enabled = req.query.get("on", "1") == "1"
            self.event("admin_autoscaler", on=self.as_enabled)
            return web.json_response({"autoscaler": self.as_enabled})

        @routes.post("/admin/proactive")
        async def admin_pro(req):
            self.pro_enabled = req.query.get("on", "0") == "1"
            self.event("admin_proactive", on=self.pro_enabled)
            return web.json_response({"proactive": self.pro_enabled})

        @routes.post("/admin/thresholds")
        async def admin_thr(req):
            """body {model: {up:{...}, down:{...}, hold_s, cooldown_s, ...}} merged into live config"""
            b = await req.json()
            for m, v in b.items():
                p = self.pools[m]
                for k, x in v.items():
                    if isinstance(x, dict) and isinstance(p.asc.get(k), dict):
                        p.asc[k] = {**p.asc[k], **x}
                    else:
                        p.asc[k] = x
            self.event("admin_thresholds", update=b)
            return web.json_response({m: p.asc for m, p in self.pools.items()})

        def find(name):
            for p in self.pools.values():
                for r in p.replicas:
                    if r.name == name:
                        return r
            raise web.HTTPNotFound(text=f"no replica {name}")

        @routes.post("/admin/wake")
        async def admin_wake(req):
            rep = find(req.query["replica"])
            if not rep.elastic:
                return web.json_response({"error": "base replica"}, status=400)
            if self.busy(rep):
                return web.json_response({"error": "transition in progress", "state": rep.state}, status=409)
            evict = req.query.get("evict", "1") == "1"
            sig = self.signals(self.pools[rep.model])
            force = req.query.get("force", "0") == "1"
            ok = await (self.wake_with_eviction(rep, "admin", sig, force=force) if evict else self.wake(rep, "admin", sig))
            return web.json_response({"ok": ok, "state": rep.state})

        @routes.post("/admin/sleep")
        async def admin_sleep(req):
            rep = find(req.query["replica"])
            if not rep.elastic:
                return web.json_response({"error": "base replica"}, status=400)
            if rep.state == "ERROR" and req.query.get("force") == "1":
                rep.set_state("AWAKE")
            ok = await self.drain_and_sleep(rep, "admin", self.signals(self.pools[rep.model]))
            return web.json_response({"ok": ok, "state": rep.state})

        @routes.post("/admin/reconcile")
        async def admin_rec(req):
            await self.reconcile()
            return web.json_response({r.name: r.state for r in self.all_elastic()})

        @routes.post("/admin/mark")
        async def admin_mark(req):
            """free-form marker into events.jsonl (e.g. test phase boundaries)"""
            b = await req.json() if req.can_read_body else {}
            self.event("mark", **b)
            return web.json_response({"ok": True})

        app = web.Application()
        app.add_routes(routes)
        return app

    # ------------------------------------------------------------------ main
    async def run(self):
        self.sess = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, force_close=False),
                                          timeout=aiohttp.ClientTimeout(total=None))
        # non-generation helper calls (/tokenize, /detokenize, ...) use their own session with
        # force_close=True: a pooled keep-alive connection idle > uvicorn's 5-s timeout_keep_alive was reused by the sparse helper calls
        # and reset by the server (ECONNRESET), which the health gating counted as a replica failure. Generation calls are unchanged.
        self.sess_helper = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, force_close=True),
                                                 timeout=aiohttp.ClientTimeout(total=None))
        await self.reconcile()
        host = self.cfg.get("host", "0.0.0.0")
        for pool in self.pools.values():
            runner = web.AppRunner(self.make_pool_app(pool), access_log=None)
            await runner.setup()
            await web.TCPSite(runner, host, pool.port).start()
        runner = web.AppRunner(self.make_control_app(), access_log=None)
        await runner.setup()
        await web.TCPSite(runner, host, self.cfg["control_port"]).start()
        self.event("listening", pools={m: p.port for m, p in self.pools.items()}, control=self.cfg["control_port"])
        await self.control_loop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json"))
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--proactive", action="store_true", help="enable the proactive declaration hook (not used in the paper)")
    ap.add_argument("--no-autoscaler", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    if a.log_dir:
        cfg["log_dir"] = a.log_dir
    if a.proactive:
        cfg.setdefault("proactive", {})["enabled"] = True
    if a.no_autoscaler:
        cfg["autoscaler"]["enabled"] = False
    asyncio.run(Gateway(cfg).run())


if __name__ == "__main__":
    main()
