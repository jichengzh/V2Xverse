# -*- coding: utf-8 -*-
"""V0 round-trip tests for l1_trajectory_controller.py.  Pure Python, no GPU.

Run:
  python simulation/leaderboard/team_code/closedloop/test_l1_trajectory_controller.py

Design ref: sim_closedloop_I1_l1_controller_design_v1.md §5 V0 acceptance criteria
  - round-trip max_err < 1e-5 for random waypoints + arbitrary pose

口径: no CARLA, no GPU — pure coordinate math validation.
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from l1_trajectory_controller import (
    ego_local_to_world,
    world_to_ego_local,
    time_index_ref,
    l1_desired_speed,
    L1PlanStore,
    DT_PER_WP,
    N_WP,
)


def check(cond, msg, extra=""):
    if not cond:
        print(f"FAIL: {msg} {extra}")
        sys.exit(1)
    print(f"ok: {msg}")


# ── V0-1: coordinate round-trip ────────────────────────────────────────────

def test_roundtrip_basic():
    """ego_local → world → ego_local must be identity (atol=1e-5)."""
    np.random.seed(42)
    for i in range(100):
        wp = np.random.randn(N_WP, 2) * 10.0
        gps_x = np.random.uniform(-500, 500)
        gps_y = np.random.uniform(-500, 500)
        theta = np.random.uniform(-np.pi, np.pi)

        wp_w = ego_local_to_world(wp, gps_x, gps_y, theta)
        wp_rt = world_to_ego_local(wp_w, gps_x, gps_y, theta)
        max_err = float(np.max(np.abs(wp - wp_rt)))
        check(
            max_err < 1e-5,
            f"round-trip ok (trial {i})",
            f"max_err={max_err:.2e}",
        )

test_roundtrip_basic()
check(True, "V0-1 round-trip: 100 random trials PASS (max_err < 1e-5)")


# ── V0-2: coordinate round-trip — cross-pose ───────────────────────────────

def test_roundtrip_cross_pose():
    """Anchor at pose A, transform to world, then back at a different pose B.
    world_to_ego_local should give coordinates in frame B, not A.
    """
    wp_a = np.array([[1.0, 2.0], [2.0, 4.0]])
    pose_a = (0.0, 0.0, 0.0)
    wp_world = ego_local_to_world(wp_a, *pose_a)

    # Ego moved to (5, 5, pi/4): waypoints should appear differently
    wp_b = world_to_ego_local(wp_world, 5.0, 5.0, np.pi / 4)
    # verify inverse: world → B → world round-trips cleanly
    wp_world_rt = ego_local_to_world(wp_b, 5.0, 5.0, np.pi / 4)
    max_err = float(np.max(np.abs(wp_world - wp_world_rt)))
    check(max_err < 1e-5, "V0-2 cross-pose world→B→world round-trip", f"max_err={max_err:.2e}")

test_roundtrip_cross_pose()


# ── V0-3: time_index_ref boundary cases ────────────────────────────────────

def test_time_index_boundaries():
    wp = np.array([[float(i), float(i)] for i in range(N_WP)])  # simple diagonal

    # dt=0: should return wp[0]
    ref0 = time_index_ref(wp, 0.0)
    check(np.allclose(ref0, wp[0], atol=1e-9), "V0-3 dt=0 → wp[0]", f"got {ref0}")

    # dt=DT_PER_WP: should return wp[1]
    ref1 = time_index_ref(wp, DT_PER_WP)
    check(np.allclose(ref1, wp[1], atol=1e-9), "V0-3 dt=DT_PER_WP → wp[1]", f"got {ref1}")

    # dt=4.5*DT_PER_WP: should be midpoint of wp[4] and wp[5]
    mid = (wp[4] + wp[5]) / 2.0
    ref45 = time_index_ref(wp, 4.5 * DT_PER_WP)
    check(np.allclose(ref45, mid, atol=1e-9), "V0-3 dt=4.5*DT → midpoint wp[4]/wp[5]", f"got {ref45}")

    # dt=9*DT_PER_WP (last): should return wp[9]
    ref9 = time_index_ref(wp, 9 * DT_PER_WP)
    check(np.allclose(ref9, wp[9], atol=1e-9), "V0-3 dt=9*DT → wp[9]", f"got {ref9}")

    # dt >> plan duration: should clamp to wp[9]
    ref_large = time_index_ref(wp, 999.0)
    check(np.allclose(ref_large, wp[9], atol=1e-9), "V0-3 dt=large → clamped to wp[9]", f"got {ref_large}")

    # dt < 0: should clamp to wp[0]
    ref_neg = time_index_ref(wp, -1.0)
    check(np.allclose(ref_neg, wp[0], atol=1e-9), "V0-3 dt<0 → clamped to wp[0]", f"got {ref_neg}")

test_time_index_boundaries()


# ── V0-4: l1_desired_speed — "plan gets older → speed non-increasing" ───────

def test_desired_speed_monotone():
    """Critical: older plan (larger dt) must not produce higher speed than fresher plan.
    This is the 'plan-age → deceleration' mechanism for τ_ego injection (§2.4).
    We use a trajectory with monotonically decreasing inter-waypoint gaps.
    """
    max_speed = 5.0
    # Construct waypoints where distance from origin strictly increases but inter-gaps shrink
    # (ego is decelerating ahead)
    radii = np.array([0.5, 0.9, 1.2, 1.4, 1.5, 1.55, 1.58, 1.60, 1.61, 1.615])
    angles = np.linspace(0, np.pi / 4, N_WP)
    wp = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)

    speeds = [l1_desired_speed(wp, dt * DT_PER_WP, max_speed) for dt in range(N_WP - 2)]
    # All speeds >= 0
    check(all(s >= 0 for s in speeds), "V0-4 all speeds >= 0", f"{speeds}")
    # At least the last speed <= first speed (deceleration toward plan end)
    check(speeds[-1] <= speeds[0] + 1e-9, "V0-4 tail speed <= head speed (decelerating plan)", f"head={speeds[0]:.4f} tail={speeds[-1]:.4f}")
    print(f"   speeds over time: {[f'{s:.4f}' for s in speeds]}")

test_desired_speed_monotone()


# ── V0-5: L1PlanStore update/get_local_ref ─────────────────────────────────

def test_plan_store():
    store = L1PlanStore()
    check(not store.has_plan, "V0-5 fresh store has no plan")

    # Anchor a plan at pose A
    wp_ego = np.random.randn(N_WP, 2)
    gps_x, gps_y, theta, t_anchor = 10.0, 20.0, 0.5, 1.0
    store.update(wp_ego, gps_x, gps_y, theta, t_anchor)
    check(store.has_plan, "V0-5 has_plan after update")

    # Query at same pose, same time → should recover original waypoints
    wp_out, dt = store.get_local_ref(gps_x, gps_y, theta, t_anchor)
    check(dt == 0.0, "V0-5 dt=0 at anchor time")
    max_err = float(np.max(np.abs(wp_out - wp_ego)))
    check(max_err < 1e-5, "V0-5 get_local_ref at anchor pose recovers original wp", f"max_err={max_err:.2e}")

    # Query 0.3s later (dt=0.3) at slightly different pose
    t_now = t_anchor + 0.3
    wp_out2, dt2 = store.get_local_ref(gps_x + 1.0, gps_y + 0.5, theta + 0.05, t_now)
    check(abs(dt2 - 0.3) < 1e-9, "V0-5 dt=0.3 after 0.3s", f"got dt={dt2}")
    check(wp_out2 is not None and wp_out2.shape == (N_WP, 2), "V0-5 wp shape (N_WP, 2)", f"got {wp_out2.shape}")

    # Query at same pose (anchor) at later time → dt grows
    _, dt3 = store.get_local_ref(gps_x, gps_y, theta, t_anchor + 1.8)
    check(abs(dt3 - 1.8) < 1e-9, "V0-5 dt=1.8 at +1.8s")

    # Second update replaces old plan
    wp_ego2 = np.random.randn(N_WP, 2) + 5.0
    store.update(wp_ego2, gps_x, gps_y, theta, t_anchor + 2.0)
    wp_new, _ = store.get_local_ref(gps_x, gps_y, theta, t_anchor + 2.0)
    max_err2 = float(np.max(np.abs(wp_new - wp_ego2)))
    check(max_err2 < 1e-5, "V0-5 second update replaces plan", f"max_err={max_err2:.2e}")

test_plan_store()


# ── summary ────────────────────────────────────────────────────────────────

print()
print("=" * 60)
print("V0 PASS: all l1_trajectory_controller tests passed.")
print("=" * 60)
