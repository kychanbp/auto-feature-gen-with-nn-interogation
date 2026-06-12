# POC Final Report — Sequential Model → Interrogation → Derived Tabular Features

**Date:** 2026-06-12 · **Plan:** `docs/POC_PLAN.md` · **Findings detail:** `reports/findings.md`

## Verdict

The POC succeeded on all three staged criteria, with the headline result that
**one interrogation pass translated the blackbox sequential model into 52
named tabular features that recover 102% of the model's behavioral
performance increment on the untouched holdout.**

| Model | Val AUC | Holdout AUC |
|---|---|---|
| App-features-only LGBM (baseline — "what you have today") | 0.7632 | 0.7517 |
| Hybrid sequential model (gated ceiling) | **0.7816** | 0.7765 |
| **App + derived-features LGBM (headline)** | 0.7839 | **0.7771** |
| Derived-features-only LGBM (diagnostic) | 0.7042 | 0.7046 |

- **Gap closure** = (app+derived − app-only) / (hybrid − app-only):
  **102.4% on holdout** (112.7% on val).
- **Behavioral-signal capture**: the derived-only model (0.7046 holdout)
  matches the NN's behavior-only head (0.704–0.707 val) — the features
  carry essentially all the behavioral signal the network learned.
- Criteria: (1) sequential model val AUC > 0.78 ✅ (0.7816); (2) one
  successful analyst pass ✅; (3) tabular evaluation on derived features ✅.

## 1. The gated sequential model

Per the plan's architecture freedom, the final hybrid is: **four blackbox NN
sequence encoders** (transformer t2 + GRUs g2/g3/g5; each consumes all six
raw history tables as event streams + a calendar monthly grid, trained
end-to-end with a behavior-only auxiliary head and app-modality dropout) →
frozen 128-dim behavioral embeddings **h** → **LightGBM late-fusion heads**
on [raw app features + h + NN scores] (5 variants over embedding subsets) →
rank-average. All behavior→score influence passes through the learned
embeddings; no hand-crafted temporal aggregate exists anywhere in the model.

Disclosure per plan: the MLP fusion head could not pass the gate
(best 0.769); swapping the head to LightGBM + ensembling cleared it
(0.7816). Iteration history: an adversarial multi-agent code review caught a
scaling bug that had **erased applicant age** (constant −5.0 for all 246K
cases) and saturated ~20% of event timestamps; sparse-channel scales were
also degenerate. Fixing these unblocked the behavioral signal.

## 2. What the model learned (one interrogation pass)

Three views over the frozen model (details + figures in `findings.md`,
`reports/figures/`):

1. **Recency-discounted delinquency is the dominant pattern.** A 3-late
   streak injected *now* raises predicted risk +10.4pp (89% of cases move);
   the same streak 18 months ago: +0.9pp. Curing the last 12 installments
   captures ~80% of the full cure effect → exponential decay, half-life
   ≈ 4–6 installments.
2. **Payment *earliness* is a continuous protective gradient.** Archetypes
   separate 2.4% → 25.3% default with near-zero overt DPD everywhere; the
   tiers differ by paying 10 vs 5 days early, history depth, and refusals.
3. **History depth itself is protective** — deleting the oldest half of
   history *raises* risk (+2.3pp top decile).
4. **Forward commitment burden matters**: top grid attribution channel is
   scheduled remaining installments (`count_installment_future`), not DPD.
5. **Registry signal = account-opening recency + debt level** (47% of
   registry attribution on `days_since_credit_opened`).
6. **Novel patterns from the unexplained embedding direction** (61% of the
   primary risk direction was unexplained by a 23-stat dictionary; raw-case
   inspection named two): **refusal bursts** (8–14 refusals, same-day
   clusters, reasons HC/SCOFR/LIMIT) and **heavy external debt on a thin
   internal file** (an interaction).
7. **Event order carries signal for ~27% of cases** (shuffle probe) —
   windows/trends needed, lifetime aggregates alone insufficient.

## 3. The derived features

52 features (spec with per-feature provenance in `findings.md` §4),
implemented as plain pandas aggregations in `src/05_derived_features.py` —
no NN at inference. Top gainers in the combined model align with the
findings: `hist_months_since_first_event` (#1), recent payment magnitude,
`card_util_last`, registry account age/recency, loan term structure,
`grid_future_installments_mean12`, `inst_max_delay_last12`,
`papp_refusal_rate`, `inst_decayed_delinq`.

## 4. Interpretation & caveats

- **Why gap closure can exceed 100%:** LGBM on clean interpretable features
  generalizes slightly better than the NN ensemble on holdout. The NN's
  value was *discovery* — it found where the signal lives and what form it
  takes; the features are its distillation. Without the NN pass, the same
  feature list would have required the manual search this POC set out to
  replace.
- The 0.78 gate was met by the hybrid with LGBM fusion + ensembling, not by
  a single NN with MLP head; behavior-only NN performance is ~0.707 val.
- IG attribution covered numeric channels; event-level categoricals
  (e.g. reject reasons) entered via the embedding analysis instead.
- One-pass constraint honored: features were specified once from the
  findings and evaluated once on holdout; no iterative refitting.
- ~5–13% of cases lack parts of the history; features are NaN there
  (LGBM-native) and flagged (`has_no_internal_history`, `has_no_registry`).

## 5. Artifacts

- Code: `src/01…06` (numbered pipeline, reproducible end-to-end)
- Findings: `reports/findings.md`; figures in `reports/figures/`
- Features: `~/.cache/monee_seq_poc/derived_features.parquet`
- Models: NN checkpoints + LGBM boosters + `final_ensemble.json` manifest in
  `~/.cache/monee_seq_poc/`
- Metrics: `final_eval.json`, importances CSVs (same cache dir)
