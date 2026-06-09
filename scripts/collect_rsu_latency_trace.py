#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Collect RSU latency trace from native CoDriving perception model forward passes.

§3.8 R-1 implementation: runs CoDriving forward on synthetic RSU-like input tensors
with CUDA-Event timing on a dedicated GPU (must be different from CARLA simulation GPU).

Usage:
    CUDA_VISIBLE_DEVICES=<infer_gpu> python scripts/collect_rsu_latency_trace.py \
        [--n_calls 500] [--warmup 20] [--out results/rsu_latency_trace.csv]

Output CSV:
    call_idx,tau_ms
    0,<float>
    1,<float>
    ...

口径: CUDA-Event only (forward pass inside the model), does NOT include:
  - voxelization / preprocessing
  - IPC round-trip (zmq)
  - ZMQ serialization / deserialization
Caller must label data as: latency_ms_source=trace_replay_codriving_4090

Design: §3.8 R-1, sim_test_design_v1.md
"""

import argparse
import csv
import os
import sys
import time

import torch
import numpy as np

# ── locate V2Xverse root ────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_V2X_ROOT = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, _V2X_ROOT)

# ── default I/O ─────────────────────────────────────────────────────────────
DEFAULT_OUT = os.path.join(_V2X_ROOT, 'results', 'rsu_latency_trace.csv')
DEFAULT_PERCEPTION_DIR = os.path.join(_V2X_ROOT, 'checkpoints', 'codriving', 'perception')

# ── realistic voxel input dimensions (from checkpoints/codriving/perception/config.yaml)
# cav_lidar_range: [-36, -12, -22, 36, 12, 14]
# voxel_size: [0.125, 0.125, ...]
# max_voxel_test: 40000, typical fill ~40-60% => ~18000-24000 voxels
# Features per voxel: 4 (x,y,z,intensity truncated to max_points_per_voxel=32)
SYNTHETIC_N_VOXELS = 20000      # representative mid-range for RSU with ~500 points
SYNTHETIC_MAX_POINTS = 32       # max points per voxel
SYNTHETIC_FEAT_DIM = 4          # x,y,z,intensity
RECORD_LEN = 2                  # ego + 1 RSU (cooperative perception)


def build_synthetic_batch(n_voxels=SYNTHETIC_N_VOXELS, device='cuda'):
    """Build a synthetic voxelized LiDAR batch that matches CoDriving perception input.

    The perception dataloader builds batches as:
        voxel_features: [N_total_voxels, max_points, feat_dim]
        voxel_coords:   [N_total_voxels, 4] (batch_idx, z, y, x)
        voxel_num_points: [N_total_voxels]
        record_len: [1]  (total agents in this sample = RECORD_LEN)

    We create two sets of voxels (ego + RSU) concatenated along dim-0.
    """
    total = n_voxels * RECORD_LEN
    voxel_features = torch.rand(total, SYNTHETIC_MAX_POINTS, SYNTHETIC_FEAT_DIM,
                                dtype=torch.float32, device=device)
    # coords: (batch_idx=0, z, y, x) — realistic grid for range [-36,-12,-22,36,12,14]
    # grid dims approx: x:576, y:192, z:9
    voxel_coords = torch.stack([
        torch.zeros(total, dtype=torch.int32, device=device),    # batch_idx
        torch.randint(0, 9, (total,), device=device).int(),       # z
        torch.randint(0, 192, (total,), device=device).int(),     # y
        torch.randint(0, 576, (total,), device=device).int(),     # x
    ], dim=1)
    voxel_num_points = torch.randint(1, SYNTHETIC_MAX_POINTS + 1,
                                     (total,), device=device).int()
    record_len = torch.tensor([RECORD_LEN], dtype=torch.long, device=device)

    return {
        'voxel_features': voxel_features,
        'voxel_coords': voxel_coords,
        'voxel_num_points': voxel_num_points,
        'record_len': record_len,
    }


def load_perception_model(perception_dir, device='cuda'):
    """Load the native CoDriving perception model from checkpoint directory."""
    import opencood.hypes_yaml.yaml_utils as yaml_utils
    from opencood.tools import train_utils

    hypes_path = os.path.join(perception_dir, 'config.yaml')
    if not os.path.exists(hypes_path):
        raise FileNotFoundError("Perception config not found: %s" % hypes_path)

    hypes = yaml_utils.load_yaml(hypes_path, opt=None)
    model = train_utils.create_model(hypes)
    model = model.to(device)

    # find checkpoint
    ckpt = None
    for fname in sorted(os.listdir(perception_dir)):
        if fname.endswith('.pth'):
            ckpt = os.path.join(perception_dir, fname)
    if ckpt is None:
        raise FileNotFoundError("No .pth checkpoint in: %s" % perception_dir)

    print("[trace] Loading checkpoint: %s" % ckpt)
    saved = torch.load(ckpt, map_location=device)
    state = saved.get('model_state_dict', saved)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print("[trace] missing=%d  unexpected=%d" % (len(missing), len(unexpected)))

    model.eval()
    return model


def run_forward_timed(model, batch, n_calls, warmup, device):
    """Run n_calls forward passes with CUDA-Event timing.

    Returns list of (call_idx, tau_ms) for the timed calls (after warmup).
    Warmup calls are NOT included in the output.

    口径: CUDA-Event between model.__call__ entry and its completion on device.
    Does NOT include batch dict creation / data transfer (already on device before
    the event starts).
    """
    results = []

    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)

    total = warmup + n_calls
    call_idx = 0

    with torch.no_grad():
        for i in range(total):
            # fresh synthetic batch each call to avoid caching / inlining effects
            b = build_synthetic_batch(device=device)

            torch.cuda.synchronize(device)
            start_evt.record()

            _ = model(b)

            end_evt.record()
            torch.cuda.synchronize(device)

            tau = start_evt.elapsed_time(end_evt)  # ms

            if i < warmup:
                print("[trace] warmup %d/%d  τ=%.2f ms" % (i + 1, warmup, tau))
            else:
                results.append((call_idx, tau))
                call_idx += 1
                if call_idx % 50 == 0:
                    print("[trace] %d/%d  τ=%.2f ms" % (call_idx, n_calls, tau))

    return results


def main():
    parser = argparse.ArgumentParser(
        description='Collect RSU latency trace from CoDriving perception (§3.8 R-1)')
    parser.add_argument('--n_calls', type=int, default=500,
                        help='Number of timed forward calls to record (default: 500)')
    parser.add_argument('--warmup', type=int, default=20,
                        help='Warmup calls before timing (default: 20)')
    parser.add_argument('--out', type=str, default=DEFAULT_OUT,
                        help='Output CSV path (default: results/rsu_latency_trace.csv)')
    parser.add_argument('--perception_dir', type=str, default=DEFAULT_PERCEPTION_DIR,
                        help='CoDriving perception checkpoint dir')
    args = parser.parse_args()

    # ── sanity: GPU isolation check ─────────────────────────────────────────
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available. Set CUDA_VISIBLE_DEVICES to an idle GPU.")
        sys.exit(1)

    device = 'cuda:0'
    gpu_name = torch.cuda.get_device_name(0)
    mem_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    mem_free_approx = (torch.cuda.get_device_properties(0).total_memory -
                       torch.cuda.memory_reserved(0)) / 1024**3
    print("[trace] GPU: %s  total=%.1fGB  free≈%.1fGB" % (gpu_name, mem_total, mem_free_approx))
    print("[trace] ⚠  Make sure this GPU is NOT the CARLA render GPU (算力隔离 §3.1)")

    # ── load model ──────────────────────────────────────────────────────────
    print("[trace] Loading CoDriving perception model ...")
    model = load_perception_model(args.perception_dir, device=device)

    # ── warm-up + timed forward passes ─────────────────────────────────────
    print("[trace] Running %d warmup + %d timed calls ..." % (args.warmup, args.n_calls))
    t0_wall = time.time()
    results = run_forward_timed(model, None, args.n_calls, args.warmup, device)
    wall_sec = time.time() - t0_wall

    tau_arr = np.array([r[1] for r in results])
    print("\n[trace] === Summary ===")
    print("  n_calls   : %d" % len(results))
    print("  wall_time : %.1f s" % wall_sec)
    print("  τ_mean    : %.2f ms" % tau_arr.mean())
    print("  τ_median  : %.2f ms" % np.median(tau_arr))
    print("  τ_p75     : %.2f ms" % np.percentile(tau_arr, 75))
    print("  τ_p95     : %.2f ms" % np.percentile(tau_arr, 95))
    print("  τ_min/max : %.2f / %.2f ms" % (tau_arr.min(), tau_arr.max()))
    print()

    # ── write CSV ────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['call_idx', 'tau_ms'])
        for call_idx, tau in results:
            writer.writerow([call_idx, '%.4f' % tau])
    print("[trace] Written: %s (%d rows)" % (args.out, len(results)))
    print("[trace] 口径: CUDA-Event forward-only, latency_ms_source=trace_replay_codriving_4090")


if __name__ == '__main__':
    main()
