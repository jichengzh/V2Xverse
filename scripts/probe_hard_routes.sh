#!/bin/bash
# =============================================================================
# scripts/probe_hard_routes.sh  --  §4.6 Task#9 难场景 early probe
#
# 3-arm × {r146 or r160} early-detection probe (证伪条件1 check):
#   arms  : 0ms (ideal) | 500ms (max-delay) | norsu (no RSU)
#
# ★ Single-card mode: CARLA + inference share the SAME GPU.
#   For injected-latency constant sweep, compute isolation is NOT needed
#   (delta = ceil(inject_ms/50), not measured wallclock). isolation=single_card_shared.
#
# ★ Parallel usage: run two instances simultaneously, one per GPU:
#   PROBE_ROUTE=146 bash scripts/probe_hard_routes.sh 3 40100 &
#   PROBE_ROUTE=160 bash scripts/probe_hard_routes.sh 4 40200 &
#   wait
#   (C-9 per-PORT isolation ensures no cross-instance collisions)
#
# Usage (single route per instance):
#   PROBE_ROUTE=<rid> bash scripts/probe_hard_routes.sh <gpu> [carla_port]
#   PROBE_ROUTE=146 bash scripts/probe_hard_routes.sh 3 40100
#   PROBE_ROUTE=160 bash scripts/probe_hard_routes.sh 4 40200
#
# 口径: latency_ms_source=injected_constant / isolation=single_card_shared /
#       latency_kind=injected_sim_arm / n_repeat=1 (deterministic)
#
# ★ DISCIPLINE: Only run after team-lead authorization + nvidia-smi guard passes.
# =============================================================================
set -u
set -o pipefail

GPU=${1:?need gpu id (single card: CARLA + inference share this GPU)}
PORT=${2:-40100}

PROBE_ROUTE=${PROBE_ROUTE:?need PROBE_ROUTE env var (e.g. PROBE_ROUTE=146)}
PROBE_INJECT_MS=(0 500)          # 2 injected arms: ideal + max-delay

REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO" || { echo "[ABORT] cannot cd $REPO"; exit 2; }

# ── Python env (must be v2xverse / Python 3.7) ───────────────────────────────
V2XVERSE_PY_BIN="/home/jichengzhi/miniconda3/envs/v2xverse/bin"
if [ -d "$V2XVERSE_PY_BIN" ]; then
    export PATH="$V2XVERSE_PY_BIN:$PATH"
    echo "[probe r${PROBE_ROUTE}] Python: $("$V2XVERSE_PY_BIN/python" --version 2>&1)"
else
    echo "[WARN] v2xverse env not found at $V2XVERSE_PY_BIN"
fi
export RECORD_PATH=""

# ── Config ────────────────────────────────────────────────────────────────────
SCEN_CONFIG="_1"
AGENT_DIR="simulation/leaderboard/team_code/agent_config"
BASE_CONFIG="$AGENT_DIR/pnp_config_codriving_lat_d0.yaml"
NORSU_CONFIG="$AGENT_DIR/pnp_config_codriving_norsu.yaml"
ISOLATION_TAG="single_card_shared"
AGG="scripts/closedloop_aggregate_v1.py"
SWEEP_CSV="results/closedloop_sweep_v1.csv"
FAIL_LOG="results/probe_r${PROBE_ROUTE}_failures.log"

mkdir -p results
> "$FAIL_LOG"

echo "============================================================"
echo "§4.6 Task#9 PROBE r${PROBE_ROUTE} × {0ms, 500ms, norsu}"
echo "  gpu=$GPU  port=$PORT  isolation=$ISOLATION_TAG"
echo "  arms=${PROBE_INJECT_MS[*]} + norsu  scen=$SCEN_CONFIG"
echo "  口径: injected_constant / single_card_shared / n_repeat=1"
echo "============================================================"

# ── gpu_guard ─────────────────────────────────────────────────────────────────
gpu_guard() {
    local gid="$1"
    local line util mem
    line=$(nvidia-smi --id="$gid" \
        --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null)
    if [ -z "$line" ]; then
        echo "[ABORT] nvidia-smi returned nothing for GPU $gid"; exit 3
    fi
    util=$(echo "$line" | awk -F',' '{gsub(/ /,"",$1);print $1}')
    mem=$(echo "$line" | awk -F',' '{gsub(/ /,"",$2);print $2}')
    if [ "$util" -gt 5 ] || [ "$mem" -gt 50 ]; then
        echo "[ABORT] GPU $gid BUSY (util=${util}% mem=${mem}MiB). Stop."
        nvidia-smi --id="$gid" \
            --query-compute-apps=pid,process_name,used_memory \
            --format=csv,noheader 2>/dev/null | sed 's/^/    /'
        exit 3
    fi
    echo "[guard] GPU $gid idle: util=${util}%  mem=${mem}MiB OK"
}

# ── teardown ──────────────────────────────────────────────────────────────────
CARLA_PID=""
teardown() {
    pkill -9 -f "leaderboard_evaluator_parameter.*--port=${PORT}\b" 2>/dev/null
    pkill -9 -f "CarlaUE4.*world-port=${PORT}\b" 2>/dev/null
    pkill -9 -f "CarlaUE4.sh.*world-port=${PORT}\b" 2>/dev/null
    if [ -n "${CARLA_PID:-}" ]; then
        kill -9 -- "-${CARLA_PID}" 2>/dev/null
        kill -9 "$CARLA_PID" 2>/dev/null
    fi
    CARLA_PID=""
    sleep 5
}
trap teardown EXIT

# ── write_inject_config <inject_ms> → prints bare agent name ──────────────────
#   Per-PORT namespace (C-9) so parallel instances never clobber each other.
write_inject_config() {
    local L="$1"
    local name="codriving_probe_p${PORT}_d${L}"
    local out="$AGENT_DIR/pnp_config_${name}.yaml"
    if [ "$out" -ef "$BASE_CONFIG" ]; then
        echo "[ABORT] generated config $out aliases the template"; exit 4
    fi
    sed -E "s/^([[:space:]]*latency_inject_ms:)[[:space:]]*[0-9]+.*$/\1 ${L}          # ★probe-injected (Task#9)/" \
        "$BASE_CONFIG" > "$out"
    local got
    got=$(grep -E "^[[:space:]]*latency_inject_ms:" "$out" | grep -oE '[0-9]+' | head -1)
    if [ -z "$got" ] || [ "$got" != "$L" ]; then
        echo "[ABORT] config injection failed: wanted ${L} got '${got}'"; exit 4
    fi
    echo "$name"
}

# ── start_carla (single-card: CARLA on same GPU as evaluator) ─────────────────
start_carla() {
    echo "[carla r${PROBE_ROUTE}] launching on GPU $GPU port $PORT ..."
    CUDA_VISIBLE_DEVICES=$GPU setsid \
        ./external_paths/carla_root/CarlaUE4.sh \
        --world-port="$PORT" -prefer-nvidia -opengl -RenderOffScreen \
        > "results/carla_probe_r${PROBE_ROUTE}_${PORT}.log" 2>&1 &
    CARLA_PID=$!
    for i in $(seq 1 90); do
        if python3 - "$PORT" <<'PY' 2>/dev/null
import socket, sys
s = socket.socket(); s.settimeout(1)
try:
    s.connect(("127.0.0.1", int(sys.argv[1]))); s.close(); sys.exit(0)
except Exception:
    sys.exit(1)
PY
        then echo "[carla] ready after ${i}s (pid $CARLA_PID)"; return 0; fi
        sleep 1
        if [ "$i" -eq 90 ]; then
            echo "[ABORT] CARLA not ready in 90s (pid $CARLA_PID)"; return 1
        fi
    done
}

# ── run_one <exp_tag> <agent_name> → 0=Completed 1=fail ──────────────────────
run_one() {
    local tag="$1" agent="$2"
    CUDA_VISIBLE_DEVICES=$GPU \
        bash scripts/eval_driving_e2e.sh "$PROBE_ROUTE" "$PORT" "$tag" 0 "$agent" "$SCEN_CONFIG"
    local ego_json="results/results_driving_${tag}/v2x_final/town05_short_collab/r${PROBE_ROUTE}_repeat0/ego_vehicle_0/results.json"
    python3 - "$ego_json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    st = d["_checkpoint"]["global_record"]["status"]
    sys.exit(0 if st == "Completed" else 1)
except Exception:
    sys.exit(1)
PY
}

# ── Guard GPU once ─────────────────────────────────────────────────────────────
gpu_guard "$GPU"

# ── Arms 1/2: injected-latency 0ms + 500ms ────────────────────────────────────
for L in "${PROBE_INJECT_MS[@]}"; do
    TAG="lat_d${L}"          # sweep-compatible tag (aggregator picks up)
    AGENT_NAME=$(write_inject_config "$L") || exit 4
    echo ""
    echo "=== r${PROBE_ROUTE} inject=${L}ms  tag=${TAG}  agent=${AGENT_NAME} ==="
    start_carla || { echo "$PROBE_ROUTE,d${L},carla_fail" >> "$FAIL_LOG"; teardown; continue; }
    if run_one "$TAG" "$AGENT_NAME"; then
        echo "[ok] r${PROBE_ROUTE} d${L}ms Completed"
    else
        echo "[retry] r${PROBE_ROUTE} d${L}ms -> retry once"
        teardown
        start_carla || { echo "$PROBE_ROUTE,d${L},carla_restart_fail" >> "$FAIL_LOG"; teardown; continue; }
        if run_one "$TAG" "$AGENT_NAME"; then
            echo "[ok-retry] r${PROBE_ROUTE} d${L}ms Completed"
        else
            echo "$PROBE_ROUTE,d${L},not_completed_x2" >> "$FAIL_LOG"
            echo "[skip] r${PROBE_ROUTE} d${L}ms failed twice"
        fi
    fi
    teardown
done

# ── Arm 3: norsu ──────────────────────────────────────────────────────────────
if [ ! -f "$NORSU_CONFIG" ]; then
    echo "[ABORT] missing $NORSU_CONFIG"; exit 5
fi
TAG="lat_norsu"
echo ""
echo "=== r${PROBE_ROUTE} NO-ROADSIDE (norsu)  tag=${TAG} ==="
start_carla || { echo "$PROBE_ROUTE,norsu,carla_fail" >> "$FAIL_LOG"; teardown; exit 1; }
if run_one "$TAG" "codriving_norsu"; then
    echo "[ok] r${PROBE_ROUTE} norsu Completed"
else
    echo "[retry] r${PROBE_ROUTE} norsu -> retry once"
    teardown
    start_carla || { echo "$PROBE_ROUTE,norsu,carla_restart_fail" >> "$FAIL_LOG"; teardown; exit 1; }
    if run_one "$TAG" "codriving_norsu"; then
        echo "[ok-retry] r${PROBE_ROUTE} norsu Completed"
    else
        echo "$PROBE_ROUTE,norsu,not_completed_x2" >> "$FAIL_LOG"
        echo "[skip] r${PROBE_ROUTE} norsu failed twice"
    fi
fi
teardown

# ── Aggregate: update sweep CSV ───────────────────────────────────────────────
echo ""
echo "[probe r${PROBE_ROUTE}] Aggregating → $SWEEP_CSV"
python3 "$AGG" --results-root results --out "$SWEEP_CSV" --isolation "$ISOLATION_TAG"

# ── Quick DS summary for this route ──────────────────────────────────────────
python3 - "$SWEEP_CSV" "$PROBE_ROUTE" <<'PY'
import csv, sys

in_csv, rid = sys.argv[1], sys.argv[2]
try:
    rows = [r for r in csv.DictReader(open(in_csv)) if r.get("sim_route_id","") == rid]
except Exception as e:
    print("  [WARN] cannot read CSV:", e); sys.exit(0)

if not rows:
    print("  [WARN] no rows for r%s in %s" % (rid, in_csv)); sys.exit(0)

print("\n  === r%s DS results ===" % rid)
by_arm = {}
for r in rows:
    arm = r.get("latency_inject_ms","") or "norsu"
    ds  = r.get("cl_driving_score","")
    rc  = r.get("cl_route_completion","")
    col = r.get("cl_collision_total","")
    label = "d%sms" % arm if arm != "norsu" else "norsu"
    try:
        by_arm[label] = (float(ds), rc, col)
    except (ValueError, TypeError):
        by_arm[label] = (None, rc, col)
    print("  %-12s DS=%-8s RC=%-6s coll=%s" % (label, ds, rc, col))

d0   = by_arm.get("d0ms",   (None,))[0]
d500 = by_arm.get("d500ms", (None,))[0]
nr   = by_arm.get("norsu",  (None,))[0]
print()
if d0 is not None and d500 is not None:
    diff = abs(d0 - d500)
    verdict = "★SIGNAL (diff=%.1f > 5)" % diff if diff > 5 else "FLAT (diff=%.1f ≤ 5)" % diff
    print("  [证伪条件1] r%s: |DS_0ms - DS_500ms| = %.1f  → %s" % (rid, diff, verdict))
if nr is not None and d0 is not None:
    print("  [norsu check] r%s: DS_0ms=%.1f  DS_norsu=%.1f  diff=%.1f" % (rid, d0, nr, d0-nr))
PY

echo ""
echo "[probe r${PROBE_ROUTE}] DONE. failures (if any):"
cat "$FAIL_LOG" 2>/dev/null | grep . | sed 's/^/  FAIL: /' || echo "  (none)"
