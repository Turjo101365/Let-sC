"""The figures of the overfitting study."""

import os

import idsse
import numpy as np


def plot_curves(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(idsse.ROOT, "reports"), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for kind, color in (("logreg", "#0f766e"), ("lgbm", "#b45309")):
        g = df[df.kind == kind].groupby("n_train")
        for col, style in (("train_spellF1", "--"), ("val_spellF1", "-")):
            m, s = g[col].mean(), g[col].std()
            ax.plot(m.index, m.values, style, color=color,
                    label="{} {}".format(kind, "train" if "train" in col else "held-out match"))
            ax.fill_between(m.index, (m - s).values, (m + s).values, color=color, alpha=0.12)
    ax.set_xlabel("training matches")
    ax.set_ylabel("spellF1 (degraded IDSSE)")
    ax.set_xticks(sorted(df.n_train.unique()))
    ax.legend(fontsize=8)
    ax.set_title("Learning curves, leave-one-match-out")
    fig.tight_layout()
    path = os.path.join(idsse.ROOT, "reports", "learning_curves.png")
    fig.savefig(path, dpi=150)
    print("wrote", path)


def plot_domain(sets, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show_cols = [("ball_speed", (0, 30), "ball speed (m/s), visible frames"),
                 ("dh", (0, 30), "nearest home player (m)"),
                 ("since_seen", (0, 250), "frames since ball last seen"),
                 ("margin_eff", (-15, 15), "approach-adjusted margin (m)")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    colors = ["#111827", "#0f766e", "#b45309"]
    for ax, (c, rng, title) in zip(axes, show_cols):
        i = names.index(c)
        for (name, (X, *_)), col in zip(sets.items(), colors):
            v = X[:, i]
            if c == "ball_speed":
                v = v[v >= 0]
            ax.hist(np.clip(v, *rng), bins=50, range=rng, density=True, histtype="step",
                    color=col, label=name)
        ax.set_title(title, fontsize=9)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    path = os.path.join(idsse.ROOT, "reports", "domain_shift.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    print("wrote", path)
