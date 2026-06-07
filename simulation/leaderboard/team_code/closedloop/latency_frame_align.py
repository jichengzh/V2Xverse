# -*- coding: utf-8 -*-
"""
Latency-aware frame alignment for V2Xverse closed-loop simulation.

Implements the design in
  multi_agent/methods/design/sim_closedloop_arch_v1.md §3.2 / §3.3.

Core idea (producer view, see design §3.2):
  - At frame j the agent submits RSU perception result + its measured/injected
    latency L_ms. We convert L to a delay in CARLA frames:
        Delta = ceil(L_ms / FRAME_MS), capped at MAX_DELAY_FRAMES.
    The result becomes "available" from frame (j + Delta).
  - At consume frame k, we pick the newest RSU result whose
    (source_frame + its Delta) <= k. If none newer than the last used one
    is available, we zero-order-hold (reuse the previous RSU result).
  - Ego self-perception is NEVER delayed and NEVER zero-order-held; only the
    RSU / other-CAV branch goes through this aligner (design §3.3-3).

CARLA runs sync @ 20 Hz => fixed_delta = 50 ms / frame (design §3.0). The
agent's wallclock blocking does NOT advance game time, so the ONLY game-time
delay source is Delta (design §3.2 invariant). Submission must therefore be
non-blocking on the agent side (design C-2 acceptance criterion).

This module is pure-python (no torch) and unit-testable in isolation.
"""

import math


FRAME_MS = 50.0          # CARLA sync 20 Hz => 50 ms / frame (design §3.0)
DEFAULT_MAX_DELAY_FRAMES = 10   # 500 ms cap, aligned w/ CoBEVFlow upper bound (design §3.3-2)


def latency_to_delay_frames(latency_ms, frame_ms=FRAME_MS,
                            max_delay_frames=DEFAULT_MAX_DELAY_FRAMES):
    """Convert a measured/injected latency (ms) to an integer frame delay.

    ceil so an unfinished frame is never made available early (safety side,
    design §3.3-2). Delta=0 only when latency_ms<=0 (the ideal/no-delay arm).
    Capped at max_delay_frames to avoid pathological latencies pushing RSU
    data into the ancient past.
    """
    if latency_ms is None or latency_ms <= 0.0:
        return 0
    delta = int(math.ceil(float(latency_ms) / float(frame_ms)))
    return min(delta, max_delay_frames)


class RsuLatencyAligner:
    """Frame-id keyed buffer of RSU perception results with delay + ZOH.

    The aligner is agnostic to *what* the RSU result payload is (it stores it
    opaquely), so it works for raw-data dicts, detection tensors, or fused
    BEV features. Placement (fusion-front, RSU-only) is enforced by the caller
    wiring it on the RSU branch only (design §3.3-3).
    """

    def __init__(self, frame_ms=FRAME_MS, max_delay_frames=DEFAULT_MAX_DELAY_FRAMES):
        self.frame_ms = frame_ms
        self.max_delay_frames = max_delay_frames
        # available_at_frame -> (source_frame, payload). We keep the mapping
        # keyed by source_frame and compute availability on read.
        self._buffer = {}            # source_frame -> dict(avail_frame, payload, latency_ms, source)
        self._last_used = None       # dict(source_frame, payload) of last consumed RSU result

    def submit(self, source_frame, payload, latency_ms, latency_source):
        """Producer: register an RSU result computed for `source_frame`.

        latency_ms: measured (in-carla) or injected (from E7) latency.
        latency_source: 'measured_in_carla' | 'injected_from_E7' (audit, design §3.3-3).
        Returns the computed delay (frames) for logging.
        """
        delta = latency_to_delay_frames(latency_ms, self.frame_ms, self.max_delay_frames)
        avail_frame = source_frame + delta
        self._buffer[source_frame] = {
            'avail_frame': avail_frame,
            'payload': payload,
            'latency_ms': latency_ms,
            'latency_source': latency_source,
            'delta': delta,
        }
        return delta

    def consume(self, k):
        """Consumer at frame k: return (payload, audit) of the RSU result to use.

        Picks the newest entry whose avail_frame <= k. If that is no newer than
        what we already used (or nothing is available yet), zero-order-hold the
        previous result. Returns (payload_or_None, audit_dict).

        audit_dict fields (design §3.3-3, 6 fields):
          step, delta, used_rsu_frame_id, is_zoh_held, latency_ms_source, zoh_age_frames
        """
        # candidates available by frame k
        avail = [(sf, e) for sf, e in self._buffer.items() if e['avail_frame'] <= k]

        chosen = None
        if avail:
            # newest available by source_frame
            sf, e = max(avail, key=lambda x: x[0])
            chosen = (sf, e)

        is_zoh = False
        if chosen is None:
            # nothing available yet -> ZOH last used (or None at the very start)
            is_zoh = True
            if self._last_used is None:
                audit = self._mk_audit(k, delta=None, used_frame=None,
                                       is_zoh=True, latency_source=None, zoh_age=None)
                return None, audit
            sf = self._last_used['source_frame']
            payload = self._last_used['payload']
            latency_source = self._last_used.get('latency_source')
            delta = self._last_used.get('delta')
        else:
            sf, e = chosen
            # if the chosen result is not newer than last used, it's effectively a hold
            if self._last_used is not None and sf <= self._last_used['source_frame']:
                is_zoh = True
                sf = self._last_used['source_frame']
                payload = self._last_used['payload']
                latency_source = self._last_used.get('latency_source')
                delta = self._last_used.get('delta')
            else:
                payload = e['payload']
                latency_source = e['latency_source']
                delta = e['delta']
                self._last_used = {
                    'source_frame': sf, 'payload': payload,
                    'latency_source': latency_source, 'delta': delta,
                }

        # zoh_age = how many frames stale the used RSU result is, relative to when
        # it *became available* (= source_frame + delta). >=0. (design §3.3-3)
        avail_frame = sf + (delta if delta is not None else 0)
        zoh_age = max(0, k - avail_frame)
        audit = self._mk_audit(k, delta=delta, used_frame=sf, is_zoh=is_zoh,
                               latency_source=latency_source, zoh_age=zoh_age)
        return payload, audit

    def gc(self, k):
        """Drop buffer entries strictly older than the last-used source frame
        (and older than max_delay window) to bound memory (design §3.3-2)."""
        keep_floor = k - self.max_delay_frames
        for sf in [s for s in self._buffer if s < keep_floor]:
            # never drop the last-used source frame
            if self._last_used is not None and sf == self._last_used['source_frame']:
                continue
            del self._buffer[sf]

    @staticmethod
    def _mk_audit(step, delta, used_frame, is_zoh, latency_source, zoh_age):
        return {
            'step': step,
            'delta': delta,
            'used_rsu_frame_id': used_frame,
            'is_zoh_held': bool(is_zoh),
            'latency_ms_source': latency_source,
            'zoh_age_frames': zoh_age,
        }
