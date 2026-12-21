# regime-icl: in-context learning under drift

[![tests](https://github.com/abhinavraj-git/regime-icl/actions/workflows/tests.yml/badge.svg)](https://github.com/abhinavraj-git/regime-icl/actions/workflows/tests.yml)
[![project page](https://img.shields.io/badge/project%20page-live-2b1d14)](https://abhinavraj-git.github.io/regime-icl/)
[![report](https://img.shields.io/badge/report-PDF-2b1d14)](https://abhinavraj-git.github.io/regime-icl/report.pdf)

**Can a frozen sequence model track a drifting rule in context, and how close does it get to the Kalman filter?**

In markets, the link between features and returns keeps shifting, the signal is buried in noise, and the outcome arrives late. This project builds a clean version of that problem, where the optimal predictor is known, and measures how much of it gated linear attention (GLA), a transformer and a GRU learn to do inside their forward pass, with frozen weights. It then tests the same models on Jane Street market data.

A research study, not a trading strategy.

📄 [Report (PDF)](https://abhinavraj-git.github.io/regime-icl/report.pdf) · 🌐 [Project page with all 588 runs](https://abhinavraj-git.github.io/regime-icl/)

## Results

| | |
|---|---|
| **0.97–0.99×** | With a clear signal (SNR 1), the best model reaches 97–99% of the best tuned classical filter's R² in all four drift families. |
| **At most a tie** | Across 16 cells × 5 models the largest ratio to the best classical method is 1.003. An early "1.3× better than Kalman" was a weak opponent: jump-aware (IMM) and robust (Huber) Kalman filters erase it. |
| **Breaks at SNR 0.01** | Skill holds to SNR 0.03 (0.69–1.00× the best filter) and collapses at 0.01, where some models do worse than predicting zero. |
| **0.34% vs 0.49%** | On 148 held-out Jane Street days, the best in-context model (GLA without a gate) trails LightGBM in weighted R². |
| **19–24 rows** | Why: the gated model trained on real data keeps under a fifth of a trading day in memory, although the real relation barely drifts. |

![Model R² as a fraction of Kalman (A) and of the best classical method per cell (B)](figures/synth_heatmap.png)

**Mechanism.** The models don't detect regime changes (gate memory 163 → 166 steps across a jump; recent-attention share 0.61 → 0.61). Instead, deeper layers lengthen their memory as noise grows (51 → 110 steps from SNR 1 to 0.01), as an optimal filter would. Linear probes read the true coefficients best from the GRU (R² 0.74).

## Setup in one paragraph

Each sequence has 512 steps of `y_t = w_t · x_t + noise` with 4 features. The coefficients `w_t` drift (AR(1), ρ = 0.999) and in *jump* streams are also redrawn at random. Noise is Gaussian or Student-t(3), SNR is 1, 0.1, 0.03 or 0.01, and labels arrive one step late. That gives 16 test cells with 2,000 sequences each. One model per architecture (4 layers, width 128, two seeds) is trained on a mixture of all settings and scored on every cell, against six opponents tuned per cell on validation data: Kalman (true and tuned), RLS, rolling ridge, an IMM jump-aware Kalman and a Huber-robust Kalman.

## Repository

```
src/icl_drift/
  data/synthetic.py        drifting-regression generator and the 16-cell grid
  data/jane_street.py      Jane Street prep: filtering, lag join, date splits, feature selection
  data/real_windows.py     real-data training and evaluation windows
  tokens.py                delay-safe tokens [x_t, x_{t-L}, y_{t-L}, flag]
  models/                  GLA (none / fixed / data gate), ALiBi transformer, GRU, shared backbone
  baselines/               Kalman (true, tuned), RLS, ridge, IMM jump-aware and robust Kalman
  train.py, sweep.py       training (synthetic and real) and multi-GPU sweeps
  evaluate.py, metrics.py  scoring, bootstrap CIs, recovery curves
  planted.py               planted-signal test on real features
  real_baselines.py        ridge, online RLS / Kalman, LightGBM on real data
  analysis/                heatmap, figures, mechanism (gates, attention, probes)
  runlog.py                every run appended to results/runs.csv with its git commit
configs/                   YAML configs for each experiment
tests/                     61 tests, including causality and shuffled-label leakage checks
results/runs.csv           all 588 logged runs
figures/                   every figure as PNG and PDF
report/main.tex            LaTeX source of the report
docs/                      project page (GitHub Pages)
```

## Reproduce

```bash
git clone https://github.com/abhinavraj-git/regime-icl && cd regime-icl
pip install -e ".[dev]" && pytest                # 61 tests
python -m icl_drift.evaluate baselines           # classical filters on all 16 cells (CPU)
python -m icl_drift.train --config configs/synth_main.yaml --model gla-data --seed 0
python -m icl_drift.analysis.heatmap             # figures/synth_heatmap.png
```

Training one model takes 7–66 minutes on a Kaggle T4 GPU. Jane Street data comes from the [Kaggle competition](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting) and is not stored in this repo.

## Limitations

Two seeds per model; small models (≤0.8M parameters); a linear synthetic world with 4 features; one real target and one 148-day test window. See the report for related work and next steps.
