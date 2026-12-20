#!/bin/bash
# Calibrate the background-load concurrency of one pool: ramp background_loadgen.py calib over <levels> with the autoscaler OFF (a held
# lat_ratio above the wake threshold would otherwise wake the elastic replica and relieve the load), then choose the SMALLEST probed level
# whose gateway lat_ratio >= <target>. Writes $WORK/background/calib/CALIB_<name>.json (format: serving/configs/calibration_example.json)
# and prints "CHOSEN <name> <conc> <ratio>". Run on an idle stack (no replay, no other background).
# Paper scenarios: L-medium = L target 2.0, L-heavy = L target 3.0, S-busy = S target 2.0, M-busy = M target 2.0.
# usage: calibrate_background.sh <name> <S|M|L> <levels e.g. 16,24,32,48> <target> [stop_at]
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../configs/env.sh"
NAME=${1:?name}; POOL=${2:?pool}; LEVELS=${3:?levels}; TARGET=${4:?target}; STOPAT=${5:-$(awk -v t="$TARGET" 'BEGIN{print t+0.9}')}
OUTD=$WORK/background/calib; mkdir -p "$OUTD"; TS=$(date -u +%Y%m%dT%H%M%SZ); OUT=$OUTD/${NAME}_$TS
CTRL=http://127.0.0.1:$PORT_GW_CONTROL
curl -s -m 5 -X POST "$CTRL/admin/autoscaler?on=0" > /dev/null; echo "autoscaler off"
trap 'curl -s -m 5 -X POST "$CTRL/admin/autoscaler?on=1" > /dev/null; echo "autoscaler on"' EXIT
"$PYTHON" "$HERE/background_loadgen.py" calib --pool "$POOL" --levels "$LEVELS" --step-s 35 --sample-s 15 --target "$TARGET" --stop-at "$STOPAT" \
  --log "$OUT.jsonl" > "$OUT.out" 2>&1 || { echo "calibration failed, see $OUT.out"; exit 1; }
"$PYTHON" - "$OUT.out" "$OUTD/CALIB_$NAME.json" "$NAME" "$POOL" "$TARGET" "$TS" <<'PY'
import json, re, sys
out, dst, name, pool, target, ts = sys.argv[1:7]; target = float(target)
m = re.search(r"CALIB_SUMMARY (\{.*\})", open(out).read())
if not m: sys.exit(f"no CALIB_SUMMARY in {out}")
d = json.loads(m.group(1))
ok = [(x["conc"], x["lat_ratio_mean"]) for x in d["levels"] if x["lat_ratio_mean"] is not None and x["lat_ratio_mean"] >= target]
res = {"scenario": name, "pool": pool, "target_lat_ratio": target, "measured_at": ts,
       "levels": [{k: x.get(k) for k in ("conc", "lat_ratio_mean", "lat_ratio_n", "probe_ratio", "gw_inflight", "running", "waiting")} for x in d["levels"]],
       "chosen_conc": ok[0][0] if ok else None, "chosen_lat_ratio": ok[0][1] if ok else None,
       "generator": {"prompt_words": d.get("prompt_words"), "max_tokens": d.get("max_tokens")},
       "idle_s_per_tok_gateway": d.get("idle_s_per_tok_gateway"), "idle_probe_s_per_tok": d.get("idle_probe_s_per_tok")}
json.dump(res, open(dst, "w"), indent=1)
print(f"CHOSEN {name} {res['chosen_conc']} {res['chosen_lat_ratio']}" if ok else f"NOT_REACHED {name}: no level reached {target}; extend the levels")
PY
