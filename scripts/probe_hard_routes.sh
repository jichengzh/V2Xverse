#!/bin/bash
# =============================================================================
# scripts/probe_hard_routes.sh  --  §4.6 Task#9 难场景 early probe
#
# 3-arm × 2-route early-detection probe (证伪条件1 check):
#   arms  : 0ms (ideal) | 500ms (max-delay) | norsu (no RSU)
#   routes: r146 (最密路口 3-junction 88°) | r160 (最长221m 3-junction)
#
# ★ Uses the SAME result-dir tags as closedloop_sweep_v1.sh (lat_d0 / lat_d500 /
#   lat_norsu) so closedloop_aggregate_v1.py picks up probe rows automatically
#   and they seed the eventual full-sweep CSV without duplicate-dir confusion.
#
# Split-GPU: CARLA=render_gpu, leaderboard+inference=infer_gpu.
# Injection mode (injected_from_E7) — delta derived from inject_ms not wallclock,
# so compute isolation is NOT needed for timing purity.
# isolation tag: separate_gpu (matching split-GPU discipline §3.1).
#
# Usage:
#   bash scripts/probe_hard_routes.sh <render_gpu> <infer_gpu> [carla_port]
#   bash scripts/probe_hard_routes.sh 3 4 40100
#
# ★ DISCIPLINE: Only run after team-lead authorization + nvidia-smi guard passes.
# =============================================================================
set -u
set -o pipefail

RENDER_GPU=${1:?need render_gpu (CARLA server)}
INFER_GPU=${2:?need infer_gpu (evaluator+inference)}
PORT=${3:-40100}

if [ "$RENDER_GPU" = "$INFER_GPU" ]; then
    echo "[ABORT] render_gpu == infer_gpu ($RENDER_GPU). Split-GPU required."; exit 2
fi

REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO" || { echo "[ABORT] cannot cd $REPO"; exit 2; }

# ── Python env (must be v2xverse / Python 3.7) ───────────────────────────────
V2XVERSE_PY_BIN="/home/jichengzhi/miniconda3/envs/v2xverse/bin"
if [ -d "$V2XVERSE_PY_BIN" ]; then
    export PATH="$V2XVERSE_PY_BIN:$PATH"
    echo "[probe] Python: $("$V2XVERSE_PY_BIN/python" --version 2>&1)"
else
    echo "[WARN] v2xverse env not found at $V2XVERSE_PY_BIN"
fi
export RECORD_PATH=""

# ── Probe config ─────────────────────────────────────────────────────────────
PROBE_ROUTES=(146 160)           # r146: 密路口  r160: 最长程
PROBE_INJECT_MS=(0 500)          # 2 injected arms: ideal + max-delay

SCEN_CONFIG="_1"
AGENT_DIR="simulation/leaderboard/team_code/agent_config"
BASE_CONFIG="$AGENT_DIR/pnp_config_codriving_lat_d0.yaml"
NORSU_CONFIG="$AGENT_DIR/pnp_config_codriving_norsu.yaml"
ISOLATION_TAG="separate_gpu"
AGG="scripts/closedloop_aggregate_v1.py"

SWEEP_CSV="results/closedloop_sweep_v1.csv"            # canonical sweep CSV
PROBE_SUMMARY="results/closedloop_probe_r146_r160.csv" # probe-only view
FAIL_LOG="results/probe_r146_r160_failures.log"

mkdir -p results
> "$FAIL_LOG"

echo "======================================================================"
echo "§4.6 Task#9 难场景探针 PROBE — r146/r160 × {0ms, 500ms, norsu}"
echo "  render_gpu=$RENDER_GPU  infer_gpu=$INFER_GPU  port=$PORT"
echo "  routes=${PROBE_ROUTES[*]}  inject_arms=${PROBE_INJECT_MS[*]} + norsu"
echo "  isolation=$ISOLATION_TAG  scen=$SCEN_CONFIG"
echo "  sweep_csv=$SWEEP_CSV  probe_summary=$PROBE_SUMMARY"
echo "======================================================================"

# ── gpu_guard ────────────────────────────────────────────────────────────────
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

# ── teardown ─────────────────────────────────────────────────────────────────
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

# ── write_inject_config <inject_ms> → prints bare agent name ─────────────────
#   Writes pnp_config_codriving_probe_p<port>_d<ms>.yaml from template.
#   NAME chosen to NOT alias the template (pnp_config_codriving_lat_d0.yaml).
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
        echo "[ABORT] config injection failed: wanted ${L} got '${got}' in $out"; exit 4
    fi
    echo "$name"
}

# ── start_carla ───────────────────────────────────────────────────────────────
start_carla() {
    echo "[carla] launching on GPU $RENDER_GPU port $PORT ..."
    CUDA_VISIBLE_DEVICES=$RENDER_GPU setsid \
        ./external_paths/carla_root/CarlaUE4.sh \
        --world-port="$PORT" -prefer-nvidia -opengl -RenderOffScreen \
        > "results/carla_probe_${PORT}.log" 2>&1 &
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

# ── run_one <route_id> <exp_tag> <agent_name> → 0=Completed 1=fail ───────────
run_one() {
    local rid="$1" tag="$2" agent="$3"
    CUDA_VISIBLE_DEVICES=$INFER_GPU \
        bash scripts/eval_driving_e2e.sh "$rid" "$PORT" "$tag" 0 "$agent" "$SCEN_CONFIG"
    local ego_json="results/results_driving_${tag}/v2x_final/town05_short_collab/r${rid}_repeat0/ego_vehicle_0/results.json"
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

# ── Guard GPUs once ───────────────────────────────────────────────────────────
gpu_guard "$RENDER_GPU"
gpu_guard "$INFER_GPU"

# ── Arms 1/2: injected-latency (0ms, 500ms) ───────────────────────────────────
# Use tags lat_d0 / lat_d500 (same as sweep) so aggregator picks them up.
for rid in "${PROBE_ROUTES[@]}"; do
    for L in "${PROBE_INJECT_MS[@]}"; do
        TAG="lat_d${L}"          # ★sweep-compatible tag
        AGENT_NAME=$(write_inject_config "$L") || exit 4
        echo ""
        echo "=== PROBE r${rid}  inject=${L}ms  agent=${AGENT_NAME} ==="
        start_carla || { echo "$rid,d${L},carla_start_fail" >> "$FAIL_LOG"; teardown; continue; }
        if run_one "$rid" "$TAG" "$AGENT_NAME"; then
            echo "[ok] r${rid} d${L}ms Completed"
        else
            echo "[retry] r${rid} d${L}ms -> retry once"
            teardown
            start_carla || { echo "$rid,d${L},carla_restart_fail" >> "$FAIL_LOG"; teardown; continue; }
            if run_one "$rid" "$TAG" "$AGENT_NAME"; then
                echo "[ok-retry] r${rid} d${L}ms Completed"
            else
                echo "$rid,d${L},status_not_completed_x2" >> "$FAIL_LOG"
                echo "[skip] r${rid} d${L}ms failed twice"
            fi
        fi
        teardown
    done
done

# ── Arm 3: norsu (no RSU, C-5) ────────────────────────────────────────────────
if [ ! -f "$NORSU_CONFIG" ]; then
    echo "[ABORT] missing $NORSU_CONFIG (C-5)"; exit 5
fi
for rid in "${PROBE_ROUTES[@]}"; do
    TAG="lat_norsu"              # ★sweep-compatible tag
    echo ""
    echo "=== PROBE r${rid}  arm NO-ROADSIDE (norsu) ==="
    start_carla || { echo "$rid,norsu,carla_start_fail" >> "$FAIL_LOG"; teardown; continue; }
    if run_one "$rid" "$TAG" "codriving_norsu"; then
        echo "[ok] r${rid} norsu Completed"
    else
        echo "[retry] r${rid} norsu -> retry once"
        teardown
        start_carla || { echo "$rid,norsu,carla_restart_fail" >> "$FAIL_LOG"; teardown; continue; }
        if run_one "$rid" "$TAG" "codriving_norsu"; then
            echo "[ok-retry] r${rid} norsu Completed"
        else
            echo "$rid,norsu,status_not_completed_x2" >> "$FAIL_LOG"
            echo "[skip] r${rid} norsu failed twice"
        fi
    fi
    teardown
done

# ── Aggregate: full sweep CSV (aggregator re-scans all lat_d*/lat_norsu dirs) ─
echo ""
echo "[probe] Aggregating → $SWEEP_CSV"
python3 "$AGG" --results-root results --out "$SWEEP_CSV" --isolation "$ISOLATION_TAG"

# ── Probe summary: filter for r146/r160 rows only ─────────────────────────────
python3 - "$SWEEP_CSV" "$PROBE_SUMMARY" <<'PY'
import csv, sys, os

in_csv, out_csv = sys.argv[1], sys.argv[2]
if not os.path.exists(in_csv):
    print("  [WARN] sweep CSV not found:", in_csv); sys.exit(0)

rows = list(csv.DictReader(open(in_csv)))
probe_rows = [r for r in rows if r.get("sim_route_id","") in ("146","160")]

if not probe_rows:
    print("  [WARN] no r146/r160 rows found in", in_csv); sys.exit(0)

with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=probe_rows[0].keys())
    w.writeheader(); w.writerows(probe_rows)

print("  Probe summary rows: %d  -> %s" % (len(probe_rows), out_csv))
print()
print("  %-5s %-10s %-8s %-6s %-6s" % ("route","arm","inject_ms","DS","RC"))
for r in probe_rows:
    rid = r.get("sim_route_id","?")
    arm = r.get("latency_inject_ms","?") or "norsu"
    ds  = r.get("cl_driving_score","?")
    rc  = r.get("cl_route_completion","?")
    print("  r%-4s %-10s %-8s %-6s %-6s" % (rid,
        ("d"+str(arm)+"ms" if arm!="norsu" else "norsu"),
        str(arm), str(ds)[:6], str(rc)[:6]))

print()
print("  === 证伪条件1 快速检验: DS_0ms vs DS_500ms ===")
by_route = {}
for r in probe_rows:
    rid = r.get("sim_route_id","?")
    arm_raw = r.get("latency_inject_ms","") or "norsu"
    try:
        ds = float(r.get("cl_driving_score",""))
    except (ValueError, TypeError):
        ds = None
    by_route.setdefault(rid, {})[str(arm_raw)] = ds

for rid in sorted(by_route):
    arms = by_route[rid]
    d0   = arms.get("0") or arms.get("0.0")
    d500 = arms.get("500") or arms.get("500.0")
    nr   = arms.get("norsu")
    parts = []
    if d0   is not None: parts.append("DS_0ms=%.1f"   % d0)
    if d500 is not None: parts.append("DS_500ms=%.1f" % d500)
    if nr   is not None: parts.append("DS_norsu=%.1f" % nr)
    if d0 is not None and d500 is not None:
        diff = abs(d0 - d500)
        verdict = "★SIGNAL(diff=%.1f>5)" % diff if diff > 5 else "FLAT(diff=%.1f≤5)" % diff
        parts.append("→ " + verdict)
    print("  r%s: %s" % (rid, "  ".join(parts)))
PY

echo ""
echo "[probe] DONE. failures (if any):"
cat "$FAIL_LOG" 2>/dev/null | grep . | sed 's/^/  FAIL: /' || echo "  (none)"
