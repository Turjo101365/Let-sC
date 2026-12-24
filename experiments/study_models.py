"""Fits a model on some matches, chooses its settings inside the training matches and scores the result."""

import itertools

import idsse_eval
import learn
import numpy as np
import possession_metrics as pm
from study_data import K_GRID, RULE_GRID, match_data, rule_for


# ----------------------------------------------------------------------------------------------
# Scoring (official scorer + hand-over timing + fragmentation)
# ----------------------------------------------------------------------------------------------
def score(gt, pred, segs):
    r = pm.evaluate(pm.label_codes(gt), pm.label_codes(pred))
    t = r["transitions"][25]
    out = {"spellF1": r["spell_f1_mean"], "macroF1": r["macro_f1"], "trans_P": t["precision"],
           "trans_R": t["recall"], "n_pred_spells": r["n_pred_spells"],
           "n_gt_spells": r["n_gt_spells"], "short_2s": idsse_eval.short_share(pred, segs)}
    out.update(idsse_eval.handover_scores(gt, pred))
    return out


def model_labels(model, md, groups, K):
    X, _ = learn.select(md["X"], md["names"], groups)
    p = learn.predict_home(model, X)
    return learn.decode_probs(p, md["preps"][8.0]["dead"], md["segs"], K, md["n"]), p


def fit_on(kind, matches, seed, groups):
    Xs, ys = [], []
    for mt in matches:
        md = match_data(mt, seed)
        X, _ = learn.select(md["X"], md["names"], groups)
        live = ~md["preps"][8.0]["dead"]
        Xs.append(X[live])
        ys.append(md["gt"][live])
    return learn.fit(kind, Xs, ys, seed=seed)


def choose_K(kind, train, seed, groups):
    """Nested LOMO inside the training matches: K maximising out-of-fold spellF1."""
    totals = {K: [] for K in K_GRID}
    for inner in train:
        rest = [t for t in train if t != inner]
        model = fit_on(kind, rest, seed, groups)
        md = match_data(inner, seed)
        for K in K_GRID:
            lab, _ = model_labels(model, md, groups, K)
            totals[K].append(score(md["gt"], lab, md["segs"])["spellF1"])
    return max(K_GRID, key=lambda K: (np.mean(totals[K]), -K))


def choose_rule(train, seed):
    best = None
    keys = list(RULE_GRID)
    for combo in itertools.product(*[RULE_GRID[k] for k in keys]):
        cfg = dict(zip(keys, combo))
        s = np.mean([score(match_data(t, seed)["gt"], rule_for(match_data(t, seed), cfg),
                           match_data(t, seed)["segs"])["spellF1"] for t in train])
        if best is None or s > best[0]:
            best = (s, cfg)
    return best[1]
