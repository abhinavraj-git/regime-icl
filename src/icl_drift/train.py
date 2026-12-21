"""Training from a YAML config.

python -m icl_drift.train --config configs/synth_sanity.yaml [--model gla-data] [--steps N] [--seed S]
python -m icl_drift.train --config configs/synth_sanity.yaml --smoke     # 60-step test, logs nothing
python -m icl_drift.train --config configs/real_main.yaml --model gla-data # real Jane Street windows

task: real  -> batches are random windows of prepared Jane Street tokens (data: path or glob to
js_prepared.npz); validation = weighted R² on the val split; the best-val checkpoint is kept (best.pt)
and scored once on test at the end.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from icl_drift import runlog
from icl_drift.baselines.kalman import kalman_ar1
from icl_drift.data.synthetic import make_cell, sample, sample_task_params
from icl_drift.evaluate import auto_device, cell_by_name, predict, run_model
from icl_drift.metrics import r2
from icl_drift.models.backbone import build_model, count_params
from icl_drift.tokens import make_tokens

ROOT = Path(__file__).resolve().parents[2]

DEFAULTS = dict(
    name=None,
    model="gla-data",
    d=4,
    T=512,
    L=1,
    steps=5000,
    batch=32,
    lr=0.0003,
    weight_decay=0.01,
    warmup=500,
    clip=1.0,
    seed=0,
    task="mixed",
    curriculum=0.2,
    loss="mse",
    huber_delta=1.0,
    dm=128,
    nl=4,
    nh=4,
    log_every=200,
    eval_every=1000,
    val_cells=[
        "smooth-gauss@snr1",
        "smooth-gauss@snr0.1",
        "jumps-gauss@snr0.1",
        "jumps-t@snr0.01",
    ],
    val_n=256,
    final_eval="all",
    device="auto",
    out_root="checkpoints",
    data=None,  # task: real -> path or glob to js_prepared.npz
    eval_keep=256,  # task: real -> each eval window scores its last eval_keep rows
)


def load_config(path, **overrides):
    cfg = dict(DEFAULTS)
    cfg.update(yaml.safe_load(open(path)) or {})
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    cfg["config_path"] = str(path)
    if cfg["name"] is None:
        cfg["name"] = f"{Path(path).stem}-{cfg['model']}-s{cfg['seed']}"
    return cfg


def draw_batch(cfg, rng, progress):
    """A fresh batch every step: mixed task distribution (with SNR curriculum) or one fixed task."""
    if cfg["task"] == "mixed":
        task = sample_task_params(rng, cfg["batch"], progress, cfg["curriculum"])
    else:
        task = dict(cfg["task"])
    x, y, _, _ = sample(cfg["batch"], cfg["T"], cfg["d"], rng=rng, **task)
    return x, y


class Validator:
    """Small fixed validation sets (validation split) with precomputed Kalman predictions."""

    def __init__(self, cfg):
        self.L, self.start = cfg["L"], cfg["L"] + 16
        self.sets = []
        for name in cfg["val_cells"]:
            cell = cell_by_name(name)
            x, y, _, _ = make_cell(cell, cfg["val_n"], cfg["T"], cfg["d"], split="val")
            pk = kalman_ar1(x, y, cell.params["rho"], cell.snr, self.L)
            self.sets.append((name, x, y, pk))

    def __call__(self, model, device):
        model.eval()
        s, out = self.start, {}
        for name, x, y, pk in self.sets:
            p = predict(model, x, y, self.L, device)
            out[name] = round(
                float(r2(y[:, s:], p[:, s:]) / r2(y[:, s:], pk[:, s:])), 4
            )
        model.train()
        return out


class RealValidator:
    """Weighted R² of the model on the val split of the real data (sliding windows)."""

    def __init__(self, cfg, data):
        self.data, self.keep = data, cfg["eval_keep"]

    def predict(self, model, device, splits):
        model.eval()

        @torch.no_grad()
        def fn(tok):
            return (
                model(torch.tensor(tok, dtype=torch.float32, device=device))
                .float()
                .cpu()
                .numpy()
            )

        p = self.data.predict(fn, self.keep, splits)
        model.train()
        return p

    def __call__(self, model, device):
        p = self.predict(model, device, (1,))
        return {
            "val_wr2_pct": round(100 * float(self.data.score(p, 1, n_boot=0)["r2"]), 4)
        }


def resolve_data(path):
    if path and any(ch in path for ch in "*?["):
        hits = sorted(glob.glob(path, recursive=True))
        if not hits:
            raise FileNotFoundError(f"no file matches {path}")
        return hits[0]
    return path


def loss_fn(cfg, pred, y):
    if cfg["loss"] == "huber":
        return F.huber_loss(pred, y, delta=cfg["huber_delta"])
    return F.mse_loss(pred, y)


def train(cfg, smoke=False):
    device = auto_device(cfg["device"])
    out = ROOT / cfg["out_root"] / cfg["name"]
    if smoke and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    real = cfg["task"] == "real"
    data = None
    if real:
        from icl_drift.data.real_windows import RealData

        data = RealData(resolve_data(cfg["data"]), cfg["T"])
        cfg["d"] = (data.d_in - 2) // 2  # checkpoints record the real input size
    model = build_model(
        cfg["model"], 2 * cfg["d"] + 2, cfg["dm"], cfg["nl"], cfg["nh"]
    ).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    warm, total = cfg["warmup"], cfg["steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1.0, (s + 1) / warm)
            * 0.5
            * (1 + math.cos(math.pi * min(1.0, s / total)))
        ),
    )

    step0, wall0, run_id = 0, 0.0, runlog.new_run_id(cfg["model"])
    last = out / "last.pt"
    if last.exists():  # resume after a crash or dead Kaggle session
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]
        step0, wall0, run_id = ck["step"], ck["wall_time"], ck["run_id"]
        print(f"resumed {run_id} from step {step0}")

    validator = RealValidator(cfg, data) if real else Validator(cfg)
    best_val = -float("inf")
    print(
        f"run {run_id} | {cfg['model']} | {count_params(model):,} params | device {device} | out {out}"
    )
    log_path, start, t0 = out / "train_log.csv", cfg["L"] + 16, time.time()

    def save(path, step):
        torch.save(
            dict(
                model=model.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                rng=rng.bit_generator.state,
                step=step,
                wall_time=wall0 + time.time() - t0,
                run_id=run_id,
                config=cfg,
                git_commit=runlog.git_commit()[0],
            ),
            path,
        )

    def log(row):
        new = not log_path.exists()
        with log_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    model.train()
    for step in range(step0, total):
        if real:
            tok, y, w = data.batch(rng, cfg["batch"])
            tok = torch.tensor(tok, dtype=torch.float32, device=device)
            y = torch.tensor(y, dtype=torch.float32, device=device)
            w = torch.tensor(w, dtype=torch.float32, device=device)
            pred = model(tok)
            # competition-weighted MSE; the first L+16 rows of a window have too little context
            loss = (w[:, start:] * (pred[:, start:] - y[:, start:]) ** 2).sum() / w[
                :, start:
            ].sum()
        else:
            x, y = draw_batch(cfg, rng, step / total)
            x = torch.tensor(x, dtype=torch.float32, device=device)
            y = torch.tensor(y, dtype=torch.float32, device=device)
            pred = model(make_tokens(x, y, cfg["L"]))
            loss = loss_fn(
                cfg, pred[:, start:], y[:, start:]
            )  # never score the first L+16 steps
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"loss became {loss.item()} at step {step}; lower lr or check the model"
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
        opt.step()
        sched.step()

        done = step + 1
        val = None
        if done % cfg["eval_every"] == 0 or done == total:
            val = validator(model, device)
            save(last, done)
            if real and val["val_wr2_pct"] > best_val:
                best_val = val["val_wr2_pct"]
                save(out / "best.pt", done)
        if done % cfg["log_every"] == 0 or val is not None or step == step0:
            el = wall0 + time.time() - t0
            lr = sched.get_last_lr()[0]
            log(
                dict(
                    step=done,
                    loss=f"{loss.item():.5f}",
                    lr=f"{lr:.2e}",
                    elapsed_s=f"{el:.0f}",
                    val_frac_kalman=json.dumps(val) if val else "",
                )
            )
            msg = f"step {done:6d} | loss {loss.item():.4f} | lr {lr:.2e} | {el:6.0f}s"
            print(msg + (f" | val {val}" if val else ""), flush=True)

    final = out / "final.pt"
    save(final, total)
    print(f"saved {final}")
    if real:
        return real_final_eval(cfg, model, validator, out, device, run_id, smoke)
    if cfg["final_eval"] and not smoke:
        cells = "all" if cfg["final_eval"] == "all" else list(cfg["final_eval"])
        run_model(final, cells, device=device)
    return final


def real_final_eval(cfg, model, validator, out, device, run_id, smoke):
    """Score the best-val checkpoint once on val and test; log rows; save predictions."""
    best = out / "best.pt" if (out / "best.pt").exists() else out / "final.pt"
    ck = torch.load(best, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    pred = validator.predict(model, device, (1, 2))
    data, rows = validator.data, []
    for code, split in ((1, "val"), (2, "test")):
        sc = data.score(pred, code, n_boot=200 if smoke else 1000)
        cov = data.coverage(pred, code)
        print(
            f"{cfg['model']:12s} {split:5s} wR2 {100 * sc['r2']:7.3f}% [{100 * sc['r2_lo']:.3f}, "
            f"{100 * sc['r2_hi']:.3f}] | daily mean {100 * sc['daily_mean']:.3f}% | days>0 "
            f"{sc['daily_pos']:.2f} | pred/y std {sc['collapse']:.3f} | coverage {cov:.4f}",
            flush=True,
        )
        rows.append(
            dict(
                run_id=run_id,
                device=runlog.device_name(device),
                config=cfg["config_path"],
                model=cfg["model"],
                seed=cfg["seed"],
                steps=ck["step"],
                wall_time_s=f"{ck['wall_time']:.0f}",
                cell=f"real-{split}",
                L=cfg["L"],
                n_seq=sc["n"],
                r2=sc["r2"],
                r2_lo=sc["r2_lo"],
                r2_hi=sc["r2_hi"],
                collapse=sc["collapse"],
                params=json.dumps(
                    dict(
                        best_step=ck["step"],
                        daily_mean=sc["daily_mean"],
                        daily_pos=sc["daily_pos"],
                        coverage=cov,
                        lr=cfg["lr"],
                        batch=cfg["batch"],
                    )
                ),
            )
        )
    np.savez(out / "real_preds.npz", pred=pred.astype(np.float32))
    if not smoke:
        runlog.log_runs(rows)
        print(f"logged {len(rows)} rows to {runlog.RUNS_CSV}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--name")
    ap.add_argument("--device")
    ap.add_argument("--data", help="task: real -> path or glob to js_prepared.npz")
    ap.add_argument(
        "--smoke", action="store_true", help="60 steps, tiny validation, logs nothing"
    )
    a = ap.parse_args()
    over = dict(
        model=a.model,
        steps=a.steps,
        seed=a.seed,
        batch=a.batch,
        name=a.name,
        device=a.device,
        data=a.data,
    )
    if a.smoke:
        over.update(
            steps=60,
            eval_every=30,
            log_every=10,
            val_n=64,
            warmup=10,
            name=f"smoke-{a.model or 'cfg'}",
        )
    train(load_config(a.config, **over), smoke=a.smoke)


if __name__ == "__main__":
    main()
