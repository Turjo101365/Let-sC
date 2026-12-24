"""Makes clean match data look like automatic tracking: jitter, jumps, missing ball and players."""

import idsse_eval
import numpy as np
import research

SIGMA = 0.0          # ball jitter: label-free calibration to BAR-ATH's noise floor chose 0 (jumps


FPS = 25


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
def degrade(m, seed, sigma=SIGMA, jump_mult=1.0, extra_missing=0.0, drop_mult=1.0, hold=1,
            live_vis=None):
    """idsse_eval.degrade with knobs for the sensitivity study."""
    rate = idsse_eval.JUMP_RATE
    idsse_eval.JUMP_RATE = rate * jump_mult
    try:
        share = idsse_eval.TRACKED_SHARE
        idsse_eval.TRACKED_SHARE = 1 - (1 - share) * drop_mult
        d = idsse_eval.degrade(m, seed, sigma)
    finally:
        idsse_eval.JUMP_RATE = rate
        idsse_eval.TRACKED_SHARE = share
    rng = np.random.default_rng(seed + 77)
    if extra_missing > 0:
        bx, by = d["raw_bx"].copy(), d["raw_by"].copy()
        n = len(bx)
        i = 0
        while i < n:
            length = int(rng.exponential(250)) + 1
            if rng.random() < extra_missing:
                bx[i:i + length] = np.nan
                by[i:i + length] = np.nan
            i += length
        d = dict(d, raw_bx=bx, raw_by=by)
    if live_vis is not None:
        # Restore whole missing runs inside play the frozen dead-ball rule calls live (label-free)
        # until live-play ball visibility reaches ``live_vis``, as on BAR-ATH where the missing
        # ball clusters in stoppages.
        live = ~research.prepare(m)["dead"]
        bx, by = d["raw_bx"].copy(), d["raw_by"].copy()
        miss = np.isnan(bx) & live
        share_missing = miss.sum() / max(live.sum(), 1)
        need = max(0.0, (1 - share_missing) and (live_vis - (1 - share_missing)) / max(share_missing, 1e-9))
        dd = np.diff(np.concatenate(([0], miss.astype(np.int8), [0])))
        for a, b in zip(np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)):
            if rng.random() < need:
                bx[a:b] = m["raw_bx"][a:b]
                by[a:b] = m["raw_by"][a:b]
        d = dict(d, raw_bx=bx, raw_by=by)
    if hold > 1:  # temporal resolution: sample-and-hold every ``hold`` frames
        idx = (np.arange(len(d["raw_bx"])) // hold) * hold
        d = dict(d, raw_bx=d["raw_bx"][idx], raw_by=d["raw_by"][idx], p_pos=d["p_pos"][idx],
                 mean_speed=d["mean_speed"][idx])
    return d
