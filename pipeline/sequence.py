"""Turns the evidence of every frame into a sequence of possessions."""

import numpy as np

from games import GAME, GAMES, anchor_video_frame, half_video_blocks


# ==============================================================================
# 5. POSSESSION SEQUENCE
# ==============================================================================
class ReliabilityAwareFusionAndRefinement:
    """Turns per-frame proximity evidence into a possession sequence.

    A team takes over only after it has been the controlling team (nearest, within
    ``control_radius``) on ``switch_frames`` consecutive ball-visible frames. Two refinements sit on
    top of that hysteresis. ``restart`` is on by default; ``backdate`` is off, because the
    label-free self-check (evaluation/self_check.py) was mixed on it -- see TECHNICAL_DOCUMENT.md:

    backdate  The file is produced offline, so once a hand-over is confirmed the frames since the
              opponent first took control are relabelled to the new team. Without this every
              hand-over is reported at least ``switch_frames`` frames late.
    restart   Every stretch of live play after a stoppage (and each half's kick-off) starts with the
              team of the player standing at the ball when it is first seen within
              ``restart_lookahead`` frames, instead of inheriting the team from before the stoppage.
    """

    def __init__(self, switch_frames=18, control_radius=3.0, backdate=False, restart=True,
                 restart_lookahead=50):
        self.switch_frames = switch_frames
        self.control_radius = control_radius
        self.backdate = backdate
        self.restart = restart
        self.restart_lookahead = restart_lookahead

    def _controller(self, f, spat_h, spat_a, min_deff_h, min_deff_a, gat_h, gat_a):
        dh, da = min_deff_h[f], min_deff_a[f]
        home_score = 0.50 * spat_h[f] + 0.50 * gat_h[f]
        away_score = 0.50 * spat_a[f] + 0.50 * gat_a[f]
        if (dh < da or home_score > away_score) and dh < self.control_radius:
            return "H"
        if (da < dh or away_score > home_score) and da < self.control_radius:
            return "A"
        return None

    def _restart_team(self, f, e_f, dead_mask, ball_vis, min_dh, min_da):
        """Team nearest the ball at the first sighting after a restart, or None."""
        for g in range(f, min(f + self.restart_lookahead, e_f + 1)):
            if dead_mask[g]:
                return None
            if ball_vis[g] and min(min_dh[g], min_da[g]) < self.control_radius:
                return "H" if min_dh[g] <= min_da[g] else "A"
        return None

    def refine_and_predict(
        self,
        dead_mask,
        spat_h,
        spat_a,
        min_dh,
        min_da,
        min_deff_h,
        min_deff_a,
        gat_h,
        gat_a,
        ball_vis,
        n_frames,
    ):
        labels = np.full(n_frames, "X", dtype=object)

        # Half boundaries and the second-half kick-off come from games.py
        blocks = half_video_blocks(GAME)
        h1_start, h1_end = blocks[0][1], blocks[0][2]
        h2_start, h2_end = blocks[1][1], blocks[1][2]
        kickoff_2nd = anchor_video_frame(GAMES[GAME]["kickoff_2nd"])

        # Between 2nd half tracking start and kickoff whistle, the game is stopped (dead ball)
        labels[h2_start:kickoff_2nd] = "D"

        # Fallback kick-off teams, used only if the restart rule cannot see who kicks off.
        halves = [
            (h1_start, h1_end, "A"),
            (kickoff_2nd, h2_end, "H"),
        ]

        for s_f, e_f, init_team in halves:
            curr_team = init_team
            streak_team, streak_len, streak_start = None, 0, -1
            after_stoppage = True  # the kick-off is a restart too

            for f in range(s_f, e_f + 1):
                if dead_mask[f]:
                    labels[f] = "D"
                    streak_team, streak_len = None, 0
                    after_stoppage = True
                    continue

                if after_stoppage:
                    after_stoppage = False
                    if self.restart:
                        team = self._restart_team(f, e_f, dead_mask, ball_vis, min_dh, min_da)
                        if team is not None:
                            curr_team = team

                if ball_vis[f]:
                    ctrl = self._controller(f, spat_h, spat_a, min_deff_h, min_deff_a, gat_h, gat_a)
                    if ctrl is not None:
                        if ctrl == streak_team:
                            streak_len += 1
                        else:
                            streak_team, streak_len, streak_start = ctrl, 1, f

                    if streak_team is not None and streak_team != curr_team                             and streak_len >= self.switch_frames:
                        curr_team = streak_team
                        if self.backdate:
                            # Streaks reset on dead ball, so these frames are all live play.
                            labels[streak_start:f] = curr_team
                        streak_len = 0

                # Ball missing or contested: possession stays with the current team.
                labels[f] = curr_team

        return labels
