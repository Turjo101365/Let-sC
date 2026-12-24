"""APEX: rule-based possession inference from the tactical tracking.
Team: Let'sC
Competition: More than a Hack 2027 (Metrica Sports & FC Barcelona)

Nothing here is trained. Every stage is a fixed, hand-written rule over the automatic tracking:

  1. Load the tactical ATD (players, ball, speeds) on the submission's frame timeline.
  2. Ball track: bridge gaps of up to 4 frames by linear interpolation; flag out-of-pitch balls.
  3. Proximity evidence ("experts"), per ball-visible frame:
     - spatial:     nearest home and away player distance, mapped through a logistic (3 m scale)
     - motion:      the same distance shortened by each player's approach speed over 0.25 s
     - interaction: the two motion distances turned into a soft share (2.5 m scale)
  4. Dead ball: 50-frame mean player speed below 1.32 m/s for 60+ frames, or ball off the pitch.
  5. Possession: a team takes over after 18 consecutive frames as the controlling team (nearest,
     within 3 m, ball moving at most 8 m/s); every restart starts with the team nearest the ball.
  6. Write frame,label for all 199,319 frames, deterministically.

    python apex_architecture_model.py
"""

import argparse
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from pipeline.tracks import TrackQualityAndMotionAnalyzer, controllable
from pipeline.evidence import InteractionExpert, MotionExpert, PhysicsExpert, SpatialExpert
from pipeline.sequence import ReliabilityAwareFusionAndRefinement

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
sys.path.insert(0, os.path.join(ROOT, "evaluation"))
from games import GAME, GAMES, require, source_frames


# ==============================================================================
# 1. INPUT DATA
# ==============================================================================
class ApexDataLoader:
    """Locates the tactical tracking files (the submission's own timeline)."""

    def __init__(self):
        self.tac_meta, self.tac_raw = require(["atd_meta", "atd_raw"], source="tactical")
        # The broadcast recording is on its own, unsynchronised timeline and is not used by any
        # stage below, so it is not required to run the pipeline.

    def get_team_slots(self):
        root = ET.parse(self.tac_meta).getroot()
        team_ids = [team.get("id") for team in root.iter("Team")]
        home_id = team_ids[0]
        slots = [player.get("teamId") for player in root.iter("Player")]
        return np.array([0 if s == home_id else 1 for s in slots], dtype=np.int8)


# ==============================================================================
# 6. SUBMISSION FILE
# ==============================================================================
class ReproducibleSubmissionEngine:
    """Exports and validates the final submission file."""

    def export(self, labels, output_paths):
        for out_path in output_paths:
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            # Unix line endings on every operating system, so the bytes never depend on the OS
            # the organisers re-run it on (Rule 3).
            with open(out_path, "w", newline="\n") as f:
                f.write("frame,label\n")
                f.writelines(f"{frame},{lbl}\n" for frame, lbl in enumerate(labels))
            print(f"[APEX Engine] Exported: {out_path}")


def run_apex_pipeline(backdate=False, restart=True, control_speed=8.0, out_paths=None):
    print("=" * 70)
    print("APEX Architecture Execution for Team Let'sC")
    print("=" * 70)
    t0 = time.time()

    # 1. Input data
    print("[1/6] Loading the tactical tracking...")
    data_loader = ApexDataLoader()
    track_teams = data_loader.get_team_slots()
    n_frames = source_frames("tactical")
    pitch = GAMES[GAME]["pitch"]

    # 2. Tracks
    print("[2/6] Parsing players and ball, bridging short ball gaps...")
    analyzer = TrackQualityAndMotionAnalyzer(pitch[0], pitch[1])
    p_pos, raw_bx, raw_by, mean_speed = analyzer.parse(data_loader.tac_raw, len(track_teams), n_frames)
    ball_x, ball_y, ball_vis, ball_out = analyzer.ball_track(raw_bx, raw_by)

    # 3-4. Evidence and dead ball
    print("[3/6] Proximity evidence (spatial, motion, interaction)...")
    spatial_expert = SpatialExpert(track_teams)
    spat_h, spat_a, min_dh, min_da = spatial_expert.compute(p_pos, ball_x, ball_y, ball_vis, n_frames)

    motion_expert = MotionExpert(track_teams)
    min_deff_h, min_deff_a = motion_expert.compute(p_pos, ball_x, ball_y, ball_vis, n_frames)

    gat_expert = InteractionExpert(track_teams)
    gat_h, gat_a = gat_expert.compute(min_deff_h, min_deff_a, ball_vis, n_frames)

    print("[4/6] Dead-ball rule...")
    physics_expert = PhysicsExpert()
    dead_mask = physics_expert.detect_stoppage(mean_speed, ball_out, n_frames)

    # 5. Possession sequence
    print("[5/6] Possession sequence (hysteresis + restart rule)...")
    control_vis = controllable(ball_x, ball_y, ball_vis, control_speed)
    fusion = ReliabilityAwareFusionAndRefinement(backdate=backdate, restart=restart)
    labels = fusion.refine_and_predict(
        dead_mask,
        spat_h,
        spat_a,
        min_dh,
        min_da,
        min_deff_h,
        min_deff_a,
        gat_h,
        gat_a,
        control_vis,
        n_frames,
    )

    # 6. Submission file
    print("[6/6] Writing the submission...")
    engine = ReproducibleSubmissionEngine()
    out_paths = out_paths or [
        os.path.join(ROOT, "evaluation/results/Let'sC.csv"),
        os.path.join(ROOT, "evaluation/results/Let_sC.csv"),
    ]
    engine.export(labels, out_paths)

    elapsed = time.time() - t0
    print(f"\n[APEX Pipeline Complete] Finished deterministically in {elapsed:.2f}s")
    counts = pd.Series(labels).value_counts().to_dict()
    print(f"Final Prediction Counts: {counts}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Regenerate Team Let'sC's possession file.")
    ap.add_argument("--backdate", action="store_true",
                    help="experimental: relabel a confirmed hand-over from when it began")
    ap.add_argument("--no-restart", action="store_true",
                    help="ablation: carry the pre-stoppage team across restarts")
    ap.add_argument("--control-speed", type=float, default=8.0,
                    help="max ball speed (m/s) at which a player can control it; 0 disables")
    ap.add_argument("--out", nargs="+", help="output CSV path(s); default evaluation/results/")
    args = ap.parse_args()
    run_apex_pipeline(backdate=args.backdate, restart=not args.no_restart,
                      control_speed=args.control_speed, out_paths=args.out)
