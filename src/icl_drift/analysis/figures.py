"""All result figures, regenerated from results/runs.csv and results/curves.csv.

  figures/snr_curve       fraction of the best classical method vs SNR, one panel per world type
  figures/recovery        excess MSE after a forced regime change (steps since the jump)
  figures/real_test       real Jane Street data: test weighted R² with 95% CIs (val shown hollow)
  figures/planted         planted signal on real features vs the same cell on synthetic features

python -m icl_drift.analysis.figures            # writes .png (300 dpi) and .pdf for each
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from icl_drift.analysis.heatmap import CLASSICAL, FAMILIES, SNRS, latest

ROOT = Path(__file__).resolve().parents[3]
RUNS, CURVES, OUT = (
    ROOT / "results" / "runs.csv",
    ROOT / "results" / "curves.csv",
    ROOT / "figures",
)

INK, MUTED, GRID = "#2b1d14", "#6b5a4e", "#e6e0da"
# categorical slots in fixed order (validated: CVD dE >= 11.8 adjacent); markers are the second channel
MODELS = ["gla-data", "gla-none", "transformer", "gru", "gla-fixed"]
COLOR = dict(zip(MODELS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#008a17"]))
MARK = dict(zip(MODELS, ["o", "s", "^", "D", "v"]))
LABEL = {
    "gla-data": "GLA (data gate)",
    "gla-none": "GLA (no gate)",
    "transformer": "Transformer",
    "gru": "GRU",
    "gla-fixed": "GLA (fixed gate)",
}
BASE_STYLE = {  # classical methods in inks, told apart by dash pattern
    "kalman": dict(color=INK, ls="--", label="Kalman (true params)"),
    "kalman_tuned": dict(color=MUTED, ls=":", label="Kalman (tuned)"),
    "kalman_jump": dict(color=INK, ls="-.", label="Jump-aware Kalman (true)"),
    "kalman_robust": dict(
        color=MUTED, ls=(0, (5, 2, 1, 2)), label="Robust jump-aware Kalman (tuned)"
    ),
}

plt.rcParams.update(
    {
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "xtick.color": INK,
        "ytick.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "lines.linewidth": 2,
    }
)


def runs():
    return pl.read_csv(RUNS, infer_schema_length=10_000)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"saved figures/{name}.png + .pdf")


def model_frac_best(df, config="synth_main"):
    """Per (model, cell): mean / min / max over seeds of R2_model / best classical R2."""
    base = latest(df.filter(pl.col("config") == "baselines"), ["model", "cell"])
    best = (
        base.filter(pl.col("model").is_in(CLASSICAL))
        .group_by("cell")
        .agg(pl.col("r2").max().alias("best"))
    )
    m = latest(
        df.filter(
            pl.col("config").str.contains(config) & pl.col("model").is_in(MODELS)
        ),
        ["model", "seed", "cell"],
    )
    m = m.join(best, on="cell").with_columns(
        (pl.col("r2") / pl.col("best")).alias("fb")
    )
    return m.group_by(["model", "cell"]).agg(
        pl.col("fb").mean().alias("mean"),
        pl.col("fb").min().alias("lo"),
        pl.col("fb").max().alias("hi"),
    )


def fig_snr_curve():
    agg = model_frac_best(runs())
    look = {(r["model"], r["cell"]): r for r in agg.iter_rows(named=True)}
    x = np.array([float(s) for s in SNRS])
    ylo, yhi = -0.6, 1.2
    fig, axes = plt.subplots(
        1, 4, figsize=(16, 4.6), sharey=True, constrained_layout=True
    )
    for ax, fam in zip(axes, FAMILIES):
        ax.axhline(1.0, color=INK, lw=1, ls="--")
        ax.axhline(0.0, color=MUTED, lw=0.8)
        for k, mdl in enumerate([m for m in MODELS if m != "gla-fixed"]):
            rows = [look.get((mdl, f"{fam}@snr{s}")) for s in SNRS]
            mean = np.array([r["mean"] if r else np.nan for r in rows])
            lo = np.array([r["lo"] if r else np.nan for r in rows])
            hi = np.array([r["hi"] if r else np.nan for r in rows])
            xs = x * (1 + 0.06 * (k - 1.5))  # small dodge so seed ranges don't overlap
            ax.plot(
                xs,
                np.clip(mean, ylo, yhi),
                color=COLOR[mdl],
                marker=MARK[mdl],
                ms=7,
                mec="white",
                mew=1.2,
                label=LABEL[mdl],
            )
            ax.vlines(
                xs,
                np.clip(lo, ylo, yhi),
                np.clip(hi, ylo, yhi),
                color=COLOR[mdl],
                lw=1.2,
                alpha=0.6,
            )
        below = [
            look[(m, f"{fam}@snr{s}")]["mean"]
            for m in MODELS
            for s in SNRS
            if (m, f"{fam}@snr{s}") in look
            and m != "gla-fixed"
            and look[(m, f"{fam}@snr{s}")]["mean"] < ylo
        ]
        if below:
            ax.annotate(
                f"off scale: {max(below):.1f} to {min(below):.1f}",
                (0.01, ylo),
                xytext=(-6, 8),
                textcoords="offset points",
                ha="right",
                fontsize=8.5,
                color=INK,
            )
        ax.set_xscale("log")
        ax.set_xticks(x, [s for s in SNRS])
        ax.minorticks_off()
        ax.invert_xaxis()
        ax.set_ylim(ylo, yhi)
        ax.set_title(fam, fontweight="bold", fontsize=11.5, loc="left")
        ax.set_xlabel("signal-to-noise ratio (harder →)", color=MUTED)
    axes[0].set_ylabel("fraction of best classical R²")
    axes[0].text(
        x[0],
        1.03,
        "ties the best classical filter",
        fontsize=8.5,
        color=MUTED,
        va="bottom",
    )
    axes[-1].legend(loc="lower left", fontsize=9)
    fig.suptitle(
        "Frozen models vs the best classical filter in each world  ·  mean of 2 seeds, bars = seed range",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=12.5,
    )
    save(fig, "snr_curve")


def fig_recovery():
    c = pl.read_csv(CURVES).filter(pl.col("curve") == "recovery")
    c = c.group_by(["model", "x"]).agg(pl.col("value").mean()).sort(["model", "x"])
    smooth = lambda v: np.convolve(
        np.pad(v, 4, mode="edge"), np.ones(9) / 9, mode="valid"
    )  # 9-step mean
    fig, ax = plt.subplots(figsize=(10, 5.4), constrained_layout=True)
    for mdl in ["gla-data", "gla-none", "transformer", "gru"]:
        d = c.filter(pl.col("model") == mdl)
        if d.height:
            ax.plot(
                d["x"],
                smooth(d["value"].to_numpy()),
                color=COLOR[mdl],
                label=LABEL[mdl],
                lw=2.2,
            )
    for name in ("kalman", "kalman_jump", "kalman_robust"):
        d = c.filter(pl.col("model") == name)
        if d.height:
            ax.plot(d["x"], smooth(d["value"].to_numpy()), lw=1.8, **BASE_STYLE[name])
    ax.set_yscale("log")
    ax.set_xlabel("steps since the regime change", color=INK)
    ax.set_ylabel("excess MSE over the oracle (log scale)")
    ax.set_xlim(0, 127)
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    ax.set_title(
        "Recovery after a forced jump (SNR 0.1)  ·  lower is better\n"
        "mean over 2,000 sequences and 2 seeds, 9-step moving average",
        loc="left",
        fontweight="bold",
        fontsize=12,
    )
    save(fig, "recovery")


def fig_real():
    df = runs().filter(pl.col("cell").str.starts_with("real-"))
    rows = []
    for (mdl,), g in df.group_by(["model"], maintain_order=True):
        if mdl == "zero":
            continue
        t = g.filter(pl.col("cell") == "real-test").sort("seed")
        v = g.filter(pl.col("cell") == "real-val")
        rows.append(
            dict(
                model=mdl,
                kind="sequence" if mdl in MODELS else "classical",
                test=t["r2"].to_numpy() * 100,
                lo=t["r2_lo"].to_numpy() * 100,
                hi=t["r2_hi"].to_numpy() * 100,
                val=float(v["r2"].mean() * 100),
            )
        )
    rows.sort(key=lambda r: r["test"].mean())
    names = {
        "lightgbm": "LightGBM (static, trees)",
        "ridge": "Ridge (static, linear)",
        "rls": "Online RLS per symbol",
        "kalman_rw": "Online random-walk Kalman",
        **LABEL,
    }
    fig, ax = plt.subplots(figsize=(10, 5.6), constrained_layout=True)
    for i, r in enumerate(rows):
        col = COLOR.get(r["model"], "#9c8f86")
        ax.barh(
            i,
            r["test"].mean(),
            height=0.6,
            color=col,
            alpha=0.9 if r["kind"] == "sequence" else 0.55,
        )
        for j, (t, lo, hi) in enumerate(zip(r["test"], r["lo"], r["hi"])):
            off = (j - (len(r["test"]) - 1) / 2) * 0.18
            ax.plot([lo, hi], [i + off] * 2, color=INK, lw=1.3)
            ax.plot(t, i + off, marker="|", color=INK, ms=9, mew=1.5)
        ax.plot(r["val"], i, marker="o", mfc="white", mec=INK, ms=7, mew=1.3)
    ax.axvline(0, color=INK, lw=1)
    ticks = [
        f"{names.get(r['model'], r['model'])}   "
        + " / ".join(f"{t:.2f}" for t in r["test"])
        + "%"
        for r in rows
    ]
    ax.set_yticks(range(len(rows)), ticks)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(
        "weighted R² on the test period, %   (bar = mean of seeds · ticks + lines = each seed with 95% CI over days)"
    )
    ax.plot(
        [],
        [],
        marker="o",
        mfc="white",
        mec=INK,
        ls="",
        label="validation period (mean)",
    )
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title(
        "Real Jane Street data: one-day-late labels, 16 features, test = last 148 days",
        loc="left",
        fontweight="bold",
        fontsize=12,
    )
    save(fig, "real_test")


def fig_planted():
    df = runs()
    synth = (
        latest(
            df.filter(
                pl.col("config").str.contains("synth_main")
                & pl.col("model").is_in(MODELS)
            ),
            ["model", "seed", "cell"],
        )
        .group_by(["model", "cell"])
        .agg(pl.col("frac_kalman").mean().alias("s"))
    )
    plant = (
        df.filter((pl.col("config") == "planted") & pl.col("model").is_in(MODELS))
        .with_columns(pl.col("cell").str.replace("planted-", ""))
        .group_by(["model", "cell"])
        .agg(pl.col("frac_kalman").mean().alias("p"))
    )
    j = synth.join(plant, on=["model", "cell"]).with_columns(
        pl.col("cell").str.split("@snr").list.get(1).cast(pl.Float64).alias("snr")
    )
    fig, ax = plt.subplots(figsize=(7.2, 6.6), constrained_layout=True)
    lim = (0.55, 1.45)
    ax.plot(lim, lim, color=INK, lw=1, ls="--")
    ax.text(
        1.43,
        1.395,
        "same as synthetic",
        rotation=45,
        fontsize=8.5,
        color=MUTED,
        ha="right",
    )
    for mdl in [m for m in MODELS if m != "gla-fixed"]:
        d = j.filter((pl.col("model") == mdl) & (pl.col("snr") >= 0.03))
        ax.scatter(
            d["s"],
            d["p"],
            s=55,
            color=COLOR[mdl],
            marker=MARK[mdl],
            edgecolor="white",
            lw=1.2,
            label=LABEL[mdl],
            zorder=3,
        )
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    ax.set_xlabel("fraction of Kalman, synthetic features")
    ax.set_ylabel("fraction of Kalman, real Jane Street features (planted signal)")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(
        "Planted-signal test: zero-shot transfer to real inputs\n12 cells with SNR ≥ 0.03, mean of 2 seeds",
        loc="left",
        fontweight="bold",
        fontsize=12,
    )
    save(fig, "planted")


def main():
    fig_snr_curve()
    fig_recovery()
    fig_real()
    fig_planted()


if __name__ == "__main__":
    main()
