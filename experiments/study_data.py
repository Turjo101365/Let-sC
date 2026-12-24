"""The prepared matches and the rule settings that every experiment of the study shares."""

import idsse
import learn
import research
from degrade import degrade

K_GRID = [0, 5, 10, 20, 40, 80]


RULE_GRID = {"switch_frames": [12, 18, 25], "boundary": ["confirm", "bounded:12", "mid"],
             "control_speed": [6.0, 8.0, 10.0], "margin": [0.0, 0.5]}


FROZEN_RULE = {"switch_frames": 18, "boundary": "confirm", "control_speed": 8.0, "margin": 0.0}


_CACHE = {}


def match_data(match, seed=0, **knobs):
    """Prepared signals, frozen-rule labels and features for one degraded match (memoised)."""
    key = (match, seed, tuple(sorted(knobs.items())))
    if key in _CACHE:
        return _CACHE[key]
    m = idsse.build(match)
    idx = idsse.MATCHES.index(match)
    d = degrade(m, seed=1000 * (seed + 1) + idx, **knobs)
    preps = {v: research.prepare(d, control_speed=v) for v in RULE_GRID["control_speed"]}
    segs = [(int(s), int(e)) for s, e in m["segments"]]
    rule = rule_labels(preps[8.0], segs, FROZEN_RULE)
    X, names = learn.features(preps[8.0], rule, m["pitch"])
    out = dict(gt=m["gt"].astype(str), segs=segs, preps=preps, rule=rule, X=X, names=names,
               n=int(m["n_frames"]), pitch=m["pitch"])
    _CACHE[key] = out
    return out


def rule_labels(prep, segs, cfg):
    ctrl = research.control(prep, margin=cfg["margin"])
    return research.decode(prep, [(s, e, research.H) for s, e in segs], ctrl,
                           switch_frames=cfg["switch_frames"], boundary=cfg["boundary"])


def rule_for(md, cfg):
    return rule_labels(md["preps"][cfg["control_speed"]], md["segs"], cfg)
