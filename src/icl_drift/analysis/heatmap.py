"""Heatmap of the main synthetic sweep: model x cell, mean over seeds.

Top panel:    fraction of Kalman (true params)   = R2_model / R2_kalman
Bottom panel: fraction of best classical per cell = R2_model / max(R2 of kalman, kalman_tuned, rls, ridge,
              kalman_jump, kalman_robust)

    python -m icl_drift.analysis.heatmap
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results" / "runs.csv"
OUT = ROOT / "figures" / "synth_heatmap"  # saved as .png and .pdf

FAMILIES = ["smooth-gauss", "smooth-t", "jumps-gauss", "jumps-t"]
FAM_SHORT = {
    "smooth-gauss": "SG",
    "smooth-t": "ST",
    "jumps-gauss": "JG",
    "jumps-t": "JT",
}
SNRS = ["1", "0.1", "0.03", "0.01"]
CELLS = [f"{f}@snr{s}" for f in FAMILIES for s in SNRS]
MODELS = ["transformer", "gla-data", "gla-fixed", "gla-none", "gru"]
CLASSICAL = ["kalman", "kalman_tuned", "rls", "ridge", "kalman_jump", "kalman_robust"]
SHORT_NAME = {
    "kalman": "KF",
    "kalman_tuned": "KF-tuned",
    "rls": "RLS",
    "ridge": "ridge",
    "kalman_jump": "KF-jump",
    "kalman_robust": "KF-rob",
}
VMIN_CLIP = -1.0  # colour scale is clipped here; the printed numbers are not

INK = "#2b1d14"  # brown-black
MUTED = "#6b5a4e"  # lighter brown for subtitles and axis notes
plt.rcParams.update(
    {
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.size": 11,
    }
)


def latest(df: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    """Keep the most recent row per key (in case a cell was evaluated twice)."""
    return df.sort("timestamp").unique(subset=keys, keep="last", maintain_order=True)


def load(config: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    df = pl.read_csv(RESULTS, infer_schema_length=10_000)
    base = latest(df.filter(pl.col("config") == "baselines"), ["model", "cell"])
    models = df.filter(
        pl.col("config").str.contains(config) & pl.col("model").is_in(MODELS)
    )
    if models.is_empty():
        raise SystemExit(
            f"no model rows with config containing '{config}'. "
            f"configs present: {df['config'].unique().to_list()}"
        )
    models = latest(models, ["model", "seed", "cell"])

    best = (
        base.filter(pl.col("model").is_in(CLASSICAL))
        .sort("r2")
        .group_by("cell")
        .agg(
            pl.col("r2").last().alias("best_r2"),
            pl.col("model").last().alias("best_model"),
        )
    )
    models = models.join(best, on="cell", how="left").with_columns(
        (pl.col("r2") / pl.col("best_r2")).alias("frac_best")
    )
    agg = models.group_by(["model", "cell"]).agg(
        pl.col("frac_kalman").mean(),
        pl.col("frac_best").mean(),
        pl.len().alias("n_seeds"),
    )
    return agg, best


def matrix(agg: pl.DataFrame, col: str) -> np.ndarray:
    lookup = {(r["model"], r["cell"]): r[col] for r in agg.iter_rows(named=True)}
    return np.array(
        [[lookup.get((m, c), np.nan) for c in CELLS] for m in MODELS], dtype=float
    )


def short(cell: str) -> str:
    fam, snr = cell.split("@snr")
    return f"{FAM_SHORT[fam]}@{snr}"


def print_table(title: str, mat: np.ndarray) -> None:
    print(f"\n{title}")
    print(f"{'':<12}" + "".join(f"{short(c):>9}" for c in CELLS))
    for m, row in zip(MODELS, mat):
        print(
            f"{m:<12}"
            + "".join(f"{v:9.2f}" if np.isfinite(v) else f"{'-':>9}" for v in row)
        )


def panel(fig, ax, mat: np.ndarray, title: str, subtitle: str) -> None:
    finite = mat[np.isfinite(mat)]
    lo = max(VMIN_CLIP, min(0.0, float(finite.min()))) if finite.size else 0.0
    hi = max(1.25, float(finite.max())) if finite.size else 1.25
    norm = TwoSlopeNorm(vmin=lo, vcenter=1.0, vmax=hi)
    im = ax.imshow(
        np.clip(mat, lo, hi),
        cmap="BrBG",
        norm=norm,
        aspect="auto",
        interpolation="nearest",
    )

    # thin white gaps between cells, wide gaps between world types
    ax.set_xticks(np.arange(-0.5, mat.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, mat.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for k in range(1, len(FAMILIES)):
        ax.axvline(k * len(SNRS) - 0.5, color="white", lw=8)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if not np.isfinite(v):
                ax.text(j, i, "–", ha="center", va="center", color=INK, fontsize=11)
                continue
            t = norm(np.clip(v, lo, hi))
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=11,
                color="white" if (t < 0.22 or t > 0.78) else INK,
            )

    ax.set_yticks(range(len(MODELS)), MODELS, fontsize=11.5)
    ax.set_xticks(range(len(CELLS)), [c.split("@snr")[1] for c in CELLS], fontsize=10.5)
    ax.tick_params(length=0, pad=6)
    ax.set_xlabel("signal-to-noise ratio (SNR)", fontsize=10.5, color=MUTED, labelpad=8)
    for s in ax.spines.values():
        s.set_visible(False)

    # world-type names on their own top axis, so they never collide with the title
    top = ax.secondary_xaxis("top")
    centers = [k * len(SNRS) + (len(SNRS) - 1) / 2 for k in range(len(FAMILIES))]
    top.set_xticks(centers, FAMILIES, fontsize=12, fontweight="bold")
    top.tick_params(length=0, pad=8)
    top.spines["top"].set_visible(False)

    # bold title, then a muted subtitle, then the world-type names: fixed offsets in points,
    # so the three lines never overlap whatever the figure size
    ax.set_title(title, loc="left", fontsize=13.5, fontweight="bold", pad=58)
    ax.annotate(
        subtitle,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(0, 36),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=10.5,
        color=MUTED,
    )

    # end ticks rounded inwards so they stay inside the colour bar
    ticks = sorted({np.ceil(lo * 100) / 100, 0.0, 0.5, 1.0, np.floor(hi * 100) / 100})
    cb = fig.colorbar(
        im,
        ax=ax,
        fraction=0.02,
        pad=0.015,
        ticks=ticks,
        extend="min" if finite.size and finite.min() < lo else "neither",
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=10, length=0)
    cb.ax.set_yticklabels([f"{t:g}" for t in ticks])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="synth_main")
    ap.add_argument("--out", type=Path, default=OUT, help="path without extension")
    args = ap.parse_args()

    agg, best = load(args.config)
    fk, fb = matrix(agg, "frac_kalman"), matrix(agg, "frac_best")
    n_seeds = sorted(set(agg["n_seeds"].to_list()))

    print_table("Fraction of Kalman (true params), mean over seeds", fk)
    print_table("Fraction of best classical per cell, mean over seeds", fb)
    lookup = {
        r["cell"]: SHORT_NAME.get(r["best_model"], r["best_model"])
        for r in best.iter_rows(named=True)
    }
    print("\nbest classical per cell:")
    print(f"{'':<12}" + "".join(f"{short(c):>9}" for c in CELLS))
    print(f"{'':<12}" + "".join(f"{lookup.get(c, '-'):>9}" for c in CELLS))
    print(f"\nseeds per (model, cell): {n_seeds}")

    fig, axes = plt.subplots(2, 1, figsize=(18, 12.5), constrained_layout=True)
    fig.get_layout_engine().set(h_pad=0.45, w_pad=0.2)
    panel(
        fig,
        axes[0],
        fk,
        "A.  Fraction of Kalman R²  (Kalman given the true parameters)",
        "1.00 = ties Kalman.   Above 1 is possible where Kalman is not optimal (jumps, fat tails).",
    )
    panel(
        fig,
        axes[1],
        fb,
        "B.  Fraction of the best classical method in each cell",
        "Best of: Kalman, tuned Kalman, RLS, rolling ridge, jump-aware Kalman, robust Kalman.   1.00 = ties the best.",
    )
    fig.suptitle(
        "In-context adaptation under drift: frozen sequence models vs classical filters",
        x=0.01,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    fig.supxlabel(
        f"Main synthetic sweep · mean of {max(n_seeds)} training seeds · label delay L = 1 · "
        f"2,000 eval sequences per cell · colour clipped at {VMIN_CLIP:g} (numbers are not)",
        x=0.01,
        ha="left",
        fontsize=10.5,
        color=MUTED,
    )

    out = args.out.with_suffix("")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"saved -> {out.with_suffix('.png')}  and  {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
