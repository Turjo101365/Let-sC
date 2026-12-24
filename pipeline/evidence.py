"""The evidence for each team from distance, movement and pressure, and the rule for a dead ball."""

import numpy as np

from pipeline.tracks import nearest_by_team


# ==============================================================================
# 3-4. PROXIMITY EVIDENCE AND DEAD-BALL RULE
# ==============================================================================
class SpatialExpert:
    """Nearest home/away player distance, mapped to a soft score with a logistic."""

    def __init__(self, track_teams, hidden_dim=64, sigma=3.0):
        self.track_teams = track_teams
        self.hidden_dim = hidden_dim
        self.sigma = sigma

    def compute(self, p_pos, bx, by, ball_vis, n_frames):
        dist = np.sqrt((p_pos[:, :, 0] - bx[:, None]) ** 2 + (p_pos[:, :, 1] - by[:, None]) ** 2)
        min_dh, min_da = nearest_by_team(dist, self.track_teams, ball_vis)
        delta = np.clip((min_da - min_dh) / self.sigma, -20.0, 20.0)
        p_h = 1.0 / (1.0 + np.exp(-delta))
        scores_h = np.where(ball_vis, p_h, 0.0).astype(np.float32)
        scores_a = np.where(ball_vis, 1.0 - p_h, 0.0).astype(np.float32)
        return scores_h, scores_a, min_dh, min_da


class MotionExpert:
    """Nearest distance shortened by each player's approach speed over ``tau`` seconds."""

    def __init__(self, track_teams, tau=0.25):
        self.track_teams = track_teams
        self.tau = tau

    def compute(self, p_pos, bx, by, ball_vis, n_frames):
        px, py = p_pos[:, :, 0], p_pos[:, :, 1]
        dx_b, dy_b = bx[:, None] - px, by[:, None] - py
        dist = np.sqrt((px - bx[:, None]) ** 2 + (py - by[:, None]) ** 2)
        prev = np.empty_like(p_pos)
        prev[0] = np.nan  # frame 0 has no previous frame
        prev[1:] = p_pos[:-1]
        vx = (px - prev[:, :, 0]) * 25.0
        vy = (py - prev[:, :, 1]) * 25.0
        with np.errstate(invalid="ignore", divide="ignore"):
            v_app = (vx * dx_b + vy * dy_b) / dist
        v_app = np.where(np.isnan(prev[:, :, 0]) | ~(dist > 1e-3), np.float32(0.0), v_app)
        deff = np.maximum(np.float32(0.0), dist - self.tau * v_app)
        vis = ball_vis.copy()
        vis[0] = False  # the original loop starts at frame 1
        return nearest_by_team(deff, self.track_teams, vis)


class InteractionExpert:
    """Soft home/away share from the two approach-adjusted distances (exp(-d / sigma))."""

    def __init__(self, track_teams, sigma=2.5):
        self.track_teams = track_teams
        self.sigma = sigma

    def compute(self, min_deff_h, min_deff_a, ball_vis, n_frames):
        a_h = np.exp(-min_deff_h / self.sigma)
        a_a = np.exp(-min_deff_a / self.sigma)
        tot = a_h + a_a + 1e-6
        gat_h = np.where(ball_vis, a_h / tot, 0.0).astype(np.float32)
        gat_a = np.where(ball_vis, a_a / tot, 0.0).astype(np.float32)
        return gat_h, gat_a


class PhysicsExpert:
    """Dead-ball rule: sustained low collective player speed, or the ball off the pitch."""

    def __init__(self, speed_thresh=1.32, min_dead_frames=60):
        self.speed_thresh = speed_thresh
        self.min_dead_frames = min_dead_frames

    def detect_stoppage(self, mean_speed, ball_out, n_frames):
        # 50-frame temporal moving average of collective kinetic velocity
        kernel = np.ones(50) / 50.0
        smooth_speed = np.convolve(mean_speed, kernel, mode="same")

        is_dead = (smooth_speed < self.speed_thresh) | ball_out
        diffs = np.diff(np.concatenate(([0], is_dead.astype(np.int8), [0])))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)

        dead_mask = np.zeros(n_frames, dtype=bool)
        for s, e in zip(starts, ends):
            if e - s >= self.min_dead_frames:
                dead_mask[s:e] = True
        return dead_mask
