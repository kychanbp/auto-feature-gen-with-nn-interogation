# Automated Feature Engineering via NN Interrogation

A proof-of-concept that replaces manual behavioral feature engineering with
a three-stage loop: **train a sequential neural network on near-raw event
history → interrogate the frozen model to read back what it learned →
translate the findings into a small set of named, interpretable tabular
features** — validated by how much of the network's edge those features
recover on an untouched holdout.

## Result

| Model | Holdout AUC |
|---|---|
| LightGBM, application features only (status quo) | 0.7517 |
| Full neural hybrid (4 sequence encoders → LightGBM fusion ensemble) | 0.7765 |
| **LightGBM, application + 52 derived features** | **0.7771** |
| LightGBM, 52 derived features alone | 0.7046 |

**Gap closure: 102%** — 52 plain-pandas features, each with documented
provenance, recover the network's entire behavioral lift. The deployable
model is an ordinary GBM; the network is only the discovery engine.

## How it works

1. **Streams, not features** (`src/01_build_streams.py`): every history
   table becomes a per-customer sequence array (channels = raw columns +
   canonical unit fixes only — no windows, decays, or counts; that search
   space is reserved for the model).
2. **Hybrid model** (`src/03*`): per-stream encoders → a 128-dim
   behavioral embedding `h` → late fusion with application features.
   All behavioral signal flows through `h`, making it the single
   interrogable object. The gate-passing head is a LightGBM ensemble on
   [app columns + `h` + NN scores] (val AUC 0.7816).
3. **Interrogation** (`src/04a/b/c`): Integrated Gradients (where the
   model looks), counterfactual perturbation (what functional forms it
   uses — e.g. recency-discounted delinquency with half-life ≈ 6 events),
   and embedding analysis (archetype clustering + direction probing; 61%
   of the main risk direction was unexplained by standard vocabulary,
   yielding genuinely novel patterns: same-day refusal bursts, external
   debt on thin internal files).
4. **Translation + verdict** (`src/05`, `src/06`): findings → 52 named
   features with measured functional forms and per-feature provenance →
   final AUC table on the holdout, scored once.

## Repository guide

| Path | Contents |
|---|---|
| `src/` | the numbered pipeline (build → baseline → train → interrogate → features → eval) |
| `docs/POC_PLAN.md` | the experiment design |
| `docs/LEARNING_NOTES.md` | **full tutorial for risk professionals with no NN background** — the method, every figure explained, glossary |
| `reports/findings.md` | interrogation findings + the 52-feature spec with provenance |
| `reports/final_report.md` | results, disclosures, limitations |
| `reports/figures/` | attribution heatmaps, forgetting curves, perturbation chart, archetype/UMAP plots |
| `.claude/skills/seq-feature-discovery/` | a **generalized, self-contained skill/playbook** for applying this method to any domain (churn, fraud, claims…), distilled from this run and adversarially reviewed |

## Data

The raw dataset (`agent-race-data/`, ~680MB: a Home-Credit-style credit
competition — application table + 6 history tables, 246K cases, 8.1% bad
rate) is **not distributed** in this repo. The pipeline expects it under
`agent-race-data/`; see `docs/POC_PLAN.md` for the schema map.

## Environment

Python 3.11 · pytorch (MPS/CUDA/CPU) · lightgbm · scikit-learn · pandas ≥3
· pyarrow · matplotlib · umap-learn. Platform-specific landmines (macOS
libomp clashes, MPS process exclusivity) are documented in the skill file.
