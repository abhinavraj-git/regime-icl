"""Mechanism analysis: what the trained models do inside.

1. jump      GLA-data gates (effective memory 1/(1-a_t)) and transformer attention mass on the last 32
             tokens, around the forced regime change at step 256 of the recovery set.
2. snr       GLA-data median effective memory per layer on smooth-gauss cells, SNR 1 -> 0.01.
             (The optimal filter averages over longer windows when the signal is noisier.)
3. probes    ridge probe from each layer's hidden state to the true coefficients w_t (jumps-gauss@snr1),
             fitted on half the sequences, R² on the other half; every synthetic model.
4. real      GLA-data effective memory on real Jane Street val windows (real-trained checkpoint) vs the
             same model class on synthetic data.

python -m icl_drift.analysis.mechanism --synth "/kaggle/input/**/synth_main-*-s0/final.pt" \
    --real "/kaggle/input/**/real_main-gla-data-s0/best.pt" --data "/kaggle/input/**/js_prepared.npz"
writes results/mechanism.json and figures/mechanism_jump.png, figures/mechanism_memory_probes.png
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from icl_drift.data.synthetic import make_cell, make_recovery_set
from icl_drift.evaluate import auto_device, cell_by_name, load_model
from icl_drift.models.attention import alibi_mask
from icl_drift.tokens import make_tokens

ROOT = Path(__file__).resolve().parents[3]
JUMP = 256
RECENT = 32


def _tok(x, y, L, device):
    x = torch.tensor(x, dtype=torch.float32, device=device)
    y = torch.tensor(y, dtype=torch.float32, device=device)
    return make_tokens(x, y, L)


def _mixer_inputs(model, tokens):
    """Input to each block's mixing layer (after its LayerNorm): list of (B, T, dm)."""
    caps, hooks = [], []
    for b in model.blocks:
        hooks.append(
            b.mix.register_forward_hook(
                lambda m, inp, out: caps.append(inp[0].detach())
            )
        )
    with torch.no_grad():
        out, hidden = model(tokens, return_hidden=True)
    for h in hooks:
        h.remove()
    return caps, hidden


@torch.no_grad()
def gla_memory(model, tokens):
    """Effective memory 1 / (1 - a_t) per layer: (nl, B, nh, T) as numpy."""
    caps, _ = _mixer_inputs(model, tokens)
    a = torch.stack([b.mix.log_gates(h).exp() for b, h in zip(model.blocks, caps)])
    return (1.0 / (1.0 - a).clamp_min(1e-6)).cpu().numpy()


@torch.no_grad()
def attention_recent_mass(model, tokens, window=RECENT):
    """Share of attention on the last `window` tokens (incl. the current one): (nl, B, nh, T)."""
    caps, _ = _mixer_inputs(model, tokens)
    out = []
    for b, h in zip(model.blocks, caps):
        m = b.mix
        B, T, _ = h.shape
        q, k, _v = m.qkv(h).view(B, T, 3, m.nh, m.dh).unbind(2)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        s = (q @ k.transpose(-1, -2)) / m.dh**0.5 + alibi_mask(
            m.nh, T, h.device, h.dtype
        )
        p = s.softmax(-1)
        t = torch.arange(T, device=h.device)
        recent = (t[None, :] <= t[:, None]) & (t[None, :] > t[:, None] - window)
        out.append((p * recent).sum(-1))
    return torch.stack(out).cpu().numpy()


def batched(fn, model, x, y, L, device, bs=32):
    parts = [
        fn(model, _tok(x[i : i + bs], y[i : i + bs], L, device))
        for i in range(0, len(x), bs)
    ]
    return np.concatenate(parts, axis=1)


def ridge_probe_r2(H, W, alpha=1.0):
    """H: (N, dm) hidden states, W: (N, d) targets. Fit on first half, R² on second half."""
    n = len(H) // 2
    mu, sd = H[:n].mean(0), H[:n].std(0) + 1e-6
    Ha, Hb = (H[:n] - mu) / sd, (H[n:] - mu) / sd
    beta = np.linalg.solve(Ha.T @ Ha + alpha * np.eye(H.shape[1]), Ha.T @ W[:n])
    res = W[n:] - Hb @ beta
    return float(1 - (res**2).sum() / ((W[n:] - W[:n].mean(0)) ** 2).sum())


def run(synth_ckpts, real_ckpt=None, data=None, n=500, device="auto", out_json=None):
    device = auto_device(device)
    models = {}
    for p in sorted(synth_ckpts):
        m, ck = load_model(p, device)
        models[ck["config"]["model"]] = (m, ck["config"])
    print("synthetic models:", list(models))
    res = {}

    # 1. around a forced jump
    x, y, w, clean = make_recovery_set(n)
    t0, t1 = JUMP - 64, JUMP + 128
    if "gla-data" in models:
        m, cfg = models["gla-data"]
        mem = batched(gla_memory, m, x, y, cfg["L"], device)  # (nl, B, nh, T)
        med = np.median(mem, axis=(1, 2))  # (nl, T): median over sequences and heads
        res["jump_gla_memory"] = {
            f"layer{l + 1}": med[l, t0:t1].round(3).tolist() for l in range(len(med))
        }
        for l in range(len(med)):
            before, after = (
                med[l, JUMP - 32 : JUMP].mean(),
                med[l, JUMP + 1 : JUMP + 9].mean(),
            )
            print(
                f"gla-data layer {l + 1}: memory {before:6.1f} steps before the jump -> {after:6.1f} just after"
            )
    if "transformer" in models:
        m, cfg = models["transformer"]
        mass = batched(attention_recent_mass, m, x, y, cfg["L"], device, bs=16).mean(
            axis=(1, 2)
        )
        res["jump_attn_recent"] = {
            f"layer{l + 1}": mass[l, t0:t1].round(4).tolist() for l in range(len(mass))
        }
        for l in range(len(mass)):
            print(
                f"transformer layer {l + 1}: mass on last {RECENT} tokens {mass[l, JUMP - 32 : JUMP].mean():.3f}"
                f" -> {mass[l, JUMP + 1 : JUMP + 9].mean():.3f}"
            )
    res["jump_window"] = [t0, t1, JUMP]

    # 2. memory vs SNR
    if "gla-data" in models:
        m, cfg = models["gla-data"]
        res["snr_memory"] = {}
        for snr in ("1", "0.1", "0.03", "0.01"):
            xs, ys, _, _ = make_cell(
                cell_by_name(f"smooth-gauss@snr{snr}"), 256, split="val"
            )
            mem = batched(gla_memory, m, xs, ys, cfg["L"], device)[:, :, :, 64:]
            res["snr_memory"][snr] = np.median(mem, axis=(1, 2, 3)).round(2).tolist()
            print(
                f"gla-data memory at SNR {snr:>4}: "
                + "  ".join(
                    f"L{l + 1} {v:6.1f}" for l, v in enumerate(res["snr_memory"][snr])
                )
            )

    # 3. coefficient probes
    xs, ys, ws, _ = make_cell(cell_by_name("jumps-gauss@snr1"), 512, split="val")
    res["probes"] = {}
    for name, (m, cfg) in models.items():
        r2s = []
        for i in range(0, 512, 64):
            with torch.no_grad():
                _, hid = m(
                    _tok(xs[i : i + 64], ys[i : i + 64], cfg["L"], device),
                    return_hidden=True,
                )
            r2s.append(
                [h[:, 64::4].reshape(-1, h.shape[-1]).cpu().numpy() for h in hid]
            )
        H = [np.concatenate([r[l] for r in r2s]) for l in range(len(r2s[0]))]
        # the hidden state at step t has seen labels up to t-L, so probe the coefficients of step t-L
        idx = np.arange(64, ws.shape[1], 4) - cfg["L"]
        W = ws[:, idx].reshape(-1, ws.shape[-1])
        res["probes"][name] = [round(ridge_probe_r2(h, W), 4) for h in H]
        print(f"probe R² of w_(t-L) by layer, {name:12s}: {res['probes'][name]}")

    # 4. real data
    if real_ckpt and data:
        from icl_drift.data.real_windows import RealData

        m, ck = load_model(real_ckpt, device)
        rd = RealData(data, T=ck["config"]["T"])
        wins = rd.eval_windows(keep=256, splits=(1,))[:256]
        tok = np.stack([rd.ser["tokens"][i, s : s + rd.T] for i, s in wins])
        skip = min(
            64, rd.T // 4
        )  # ignore the first steps of each window (little context)
        mem = np.concatenate(
            [
                gla_memory(m, torch.tensor(tok[j : j + 32], device=device))
                for j in range(0, len(tok), 32)
            ],
            axis=1,
        )[:, :, :, skip:]
        res["real_memory"] = np.median(mem, axis=(1, 2, 3)).round(2).tolist()
        print(
            "real-trained gla-data memory on real val windows: "
            + "  ".join(f"L{l + 1} {v:6.1f}" for l, v in enumerate(res["real_memory"]))
        )

    out_json = Path(out_json or ROOT / "results" / "mechanism.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    print(f"saved {out_json}")
    return res


def plot(res_path=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from icl_drift.analysis.figures import INK, MUTED, save

    res = json.loads(Path(res_path or ROOT / "results" / "mechanism.json").read_text())
    layer_col = [
        "#9dc8f7",
        "#519ced",
        "#2370cd",
        "#0e3d7e",
    ]  # one blue ramp, layer 1 light -> 4 dark
    t0, t1, jump = res["jump_window"]
    ts = np.arange(t0, t1)

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), constrained_layout=True)
    if "jump_gla_memory" in res:
        ax = axes[0]
        for l, (k, v) in enumerate(res["jump_gla_memory"].items()):
            ax.plot(
                ts, v, color=layer_col[l % 4], lw=2, label=k.replace("layer", "layer ")
            )
        ax.set_yscale("log")
        ax.set_ylabel("effective memory 1/(1−gate), steps (median)")
        ax.set_title(
            "GLA (data gate): memory around a regime change",
            loc="left",
            fontweight="bold",
        )
    if "jump_attn_recent" in res:
        ax = axes[1]
        for l, (k, v) in enumerate(res["jump_attn_recent"].items()):
            ax.plot(
                ts, v, color=layer_col[l % 4], lw=2, label=k.replace("layer", "layer ")
            )
        ax.set_ylabel(f"attention share on the last {RECENT} tokens")
        ax.set_title(
            "Transformer: attention on the last 32 tokens",
            loc="left",
            fontweight="bold",
        )
    for ax in axes:
        ax.axvline(jump, color=INK, lw=1, ls="--")
        ax.text(jump + 2, ax.get_ylim()[1], "jump", va="top", fontsize=9, color=INK)
        ax.set_xlabel("time step (forced jump at 256, SNR 0.1)", color=MUTED)
        ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "mechanism_jump")

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), constrained_layout=True)
    if "snr_memory" in res:
        ax = axes[0]
        snrs = list(res["snr_memory"])
        vals = np.array([res["snr_memory"][s] for s in snrs])  # (n_snr, nl)
        for l in range(vals.shape[1]):
            ax.plot(
                range(len(snrs)),
                vals[:, l],
                color=layer_col[l % 4],
                marker="o",
                ms=7,
                mec="white",
                lw=2,
                label=f"layer {l + 1}, synthetic",
            )
        if "real_memory" in res:
            for l, v in enumerate(res["real_memory"]):
                ax.axhline(v, color=layer_col[l % 4], lw=1.2, ls=":")
            ax.text(
                len(snrs) - 1,
                max(res["real_memory"]),
                "dotted: real-trained model on real data",
                ha="right",
                va="bottom",
                fontsize=8.5,
                color=MUTED,
            )
        ax.set_xticks(range(len(snrs)), [f"SNR {s}" for s in snrs])
        ax.set_yscale("log")
        ax.set_ylabel("effective memory, steps (median)")
        ax.set_title(
            "GLA (data gate): memory length vs noise",
            loc="left",
            fontweight="bold",
        )
        ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    if "probes" in res:
        from icl_drift.analysis.figures import COLOR, LABEL, MARK

        ax = axes[1]
        for name, v in res["probes"].items():
            ax.plot(
                range(1, len(v) + 1),
                v,
                color=COLOR.get(name, INK),
                marker=MARK.get(name, "o"),
                ms=8,
                mec="white",
                lw=2,
                label=LABEL.get(name, name),
            )
        ax.set_xticks(range(1, max(len(v) for v in res["probes"].values()) + 1))
        ax.set_xlabel("layer", color=MUTED)
        ax.set_ylabel("probe R² for the true coefficients w")
        ax.set_ylim(0, 1)
        ax.set_title(
            "Linear probe: is the true w readable from each layer?\n"
            "jumps-gauss, SNR 1 · fit on half the sequences, scored on the rest",
            loc="left",
            fontweight="bold",
        )
        ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "mechanism_memory_probes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--synth", default="", help="glob for synthetic final.pt checkpoints (one seed)"
    )
    ap.add_argument(
        "--real", default="", help="glob for the real-trained gla-data best.pt"
    )
    ap.add_argument(
        "--data", default="", help="glob for js_prepared.npz (needed with --real)"
    )
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    if not a.plot_only:
        g = lambda p: sorted(glob.glob(p, recursive=True)) if p else []
        real, data = g(a.real), g(a.data)
        run(
            g(a.synth),
            real[0] if real else None,
            data[0] if data else None,
            a.n,
            a.device,
        )
    plot()


if __name__ == "__main__":
    main()
