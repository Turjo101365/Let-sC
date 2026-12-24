"""Ball and player tracks: reading them, filling short gaps, distances and speeds."""

import numpy as np
import pandas as pd


# ==============================================================================
# 2. BALL AND PLAYER TRACKS
# ==============================================================================
class TrackQualityAndMotionAnalyzer:
    """Parses the raw ATD and builds the ball track the rest of the pipeline uses."""

    def __init__(self, length, width, gap_limit=4):
        self.length = length
        self.width = width
        self.gap_limit = gap_limit

    def parse(self, raw_path, n_slots, n_frames):
        """Player positions (m), raw ball positions (m, NaN when missing), mean player speed."""
        ball_x = np.full(n_frames, np.nan, dtype=np.float32)
        ball_y = np.full(n_frames, np.nan, dtype=np.float32)
        mean_speed = np.zeros(n_frames, dtype=np.float32)
        p_pos = np.full((n_frames, n_slots, 2), np.nan, dtype=np.float32)

        with open(raw_path) as f:
            for line in f:
                parts = line.strip().split(":")
                if len(parts) != 3:
                    continue
                fid = int(parts[0]) - 1
                if fid >= n_frames:
                    break

                speeds = []
                for slot, p_str in enumerate(parts[1].split(";")):
                    if p_str and p_str[0] != "N":
                        c1 = p_str.find(",")
                        c2 = p_str.find(",", c1 + 1)
                        px = float(p_str[:c1]) * self.length
                        py = float(p_str[c1 + 1 : c2]) * self.width
                        spd = p_str[c2 + 1 :]
                        if spd != "NaN":
                            speeds.append(float(spd))
                        p_pos[fid, slot, 0] = px
                        p_pos[fid, slot, 1] = py

                if speeds:
                    mean_speed[fid] = sum(speeds) / len(speeds)

                ball_str = parts[2]
                if ball_str and ball_str[0] != "N":
                    c1 = ball_str.find(",")
                    c2 = ball_str.find(",", c1 + 1)
                    ball_x[fid] = float(ball_str[:c1]) * self.length
                    ball_y[fid] = float(ball_str[c1 + 1 : c2]) * self.width

        return p_pos, ball_x, ball_y, mean_speed

    def ball_track(self, ball_x, ball_y):
        """Bridge ball gaps of up to ``gap_limit`` frames linearly; flag off-pitch frames."""
        s_x = pd.Series(ball_x).interpolate(method="linear", limit=self.gap_limit).values
        s_y = pd.Series(ball_y).interpolate(method="linear", limit=self.gap_limit).values
        ball_vis = ~np.isnan(s_x)
        ball_out = (s_x < 0) | (s_x > self.length) | (s_y < 0) | (s_y > self.width)
        return s_x, s_y, ball_vis, ball_out


def nearest_by_team(dist, track_teams, ball_vis):
    """Per-frame minimum of ``dist`` (frames x slots) over home and away slots; 999 if none."""
    out = []
    for team in (0, 1):
        d = np.where(np.isnan(dist[:, track_teams == team]), np.float32(np.inf),
                     dist[:, track_teams == team]).min(axis=1)
        d = np.where(np.isinf(d) | ~ball_vis, np.float32(999.0), d).astype(np.float32)
        out.append(d)
    return out


def ball_ground_speed(ball_x, ball_y, fps=25):
    """Ball speed (m/s) from a 5-frame centred position average; NaN where unknown."""
    sx = pd.Series(ball_x).rolling(5, center=True, min_periods=5).mean().values
    sy = pd.Series(ball_y).rolling(5, center=True, min_periods=5).mean().values
    v = np.full(len(ball_x), np.nan, dtype=np.float32)
    v[1:] = np.hypot(np.diff(sx), np.diff(sy)) * fps
    return v


def controllable(ball_x, ball_y, ball_vis, max_speed):
    """Frames on which a player can be in control of the ball.

    A ball moving faster than ``max_speed`` over the ground is a pass, shot or clearance in flight,
    so nobody controls it on that frame: it counts as no evidence, exactly like a missing ball.
    Frames whose speed is unknown keep their visibility. ``max_speed`` of None or 0 disables this.
    """
    if not max_speed:
        return ball_vis
    return ball_vis & ~(ball_ground_speed(ball_x, ball_y) > max_speed)
