# POC: Sequential Default Model → Interrogation → Derived Tabular Features

## Context

Manual feature engineering for credit-default models burns analyst time on temporal-aggregation combinatorics (window × statistic × decay × condition). This POC tests an alternative division of labor: a sequential deep model consumes (near-)raw event/monthly history and searches that hypothesis space implicitly; we then **interrogate the trained model** (not a brute-force feature library) to extract what it learned, translate the findings into a small set of named tabular features, and measure how much of the sequence model's performance those features alone recover.

Dataset: `agent-race-data/` — 246K applications (`train.parquet`, target `target_event_flag`, 8.1% positive), with history in 6 tables: installment payment events (13.6M rows), card monthly (3.8M), POS monthly (10M), prior applications (1.67M), external registry accounts (1.7M) + monthly status codes (27.3M). No existing code — greenfield.

**Confirmed scope:** all sequence sources incl. credit registry; full interrogation bundle (attribution + perturbation + embedding); staged success criteria:

1. **Gate:** sequential model reaches **validation AUC > 0.78**.
2. Apply the analyst (interrogation) step **once**.
3. Evaluate tabular models on the derived features — headline: app + derived vs app-only (incremental gap-closure); diagnostic: derived-only.

## Guiding principle

Human input stops at schema-level encoding: every column of every table becomes a model input channel (no column curation); only canonical per-event unit-fixes are added alongside raw columns (delay = paid_date − due_date, payment_ratio, utilization). All temporal-pattern discovery (windows, recency decay, trends, streaks, interactions) is left to the model and extracted back out via interrogation.

## Hardware / environment

- Apple M3 Max, 36GB RAM, 14 cores → PyTorch on **MPS**.
- New conda env **`monee_seq_poc`** (py311): `pytorch lightgbm scikit-learn pandas pyarrow matplotlib captum umap-learn`.
- ⚠️ Project lives in a Google Drive synced folder — multi-GB tensor caches and checkpoints go to **`~/.cache/monee_seq_poc/`** (not synced); only code, reports, and small figures live in the project.

## Project layout (new)

```
docs/POC_PLAN.md            # this plan
src/
  00_env_check.py           # versions, MPS available
  01_build_streams.py       # splits + cached per-stream arrays → ~/.cache/monee_seq_poc/
  02_baseline_lgbm.py       # application-features-only LGBM (context reference row)
  03_train_seq.py           # multi-stream sequence model; gate: val AUC > 0.78
  04a_attribution.py        # integrated gradients heatmaps
  04b_perturbation.py       # counterfactual edit catalog
  04c_embedding.py          # archetype clustering + predictive-direction probing
  05_derived_features.py    # implement curated features in pandas
  06_tabular_eval.py        # LGBM on derived features ONLY + final AUC table
reports/findings.md, final_report.md, figures/
```

## Stage 1 — Sequential model (gate: val AUC > 0.78)

### Splits
Stratified by target, fixed seed: **train 70% / val 15% / holdout 15%**. Val drives early stopping, the 0.78 gate, and interrogation. Holdout is touched once, at the end, for the final report (keeps feature selection honest — interrogation sees val, never holdout).

### Inputs — fixed constraints, free encoding

**Fixed** (this is the point of the POC):
- All 6 history tables in scope; every column is available as an input channel (no column curation). Only canonical unit-fixes may be added alongside raw columns (delay = paid − due date, payment_ratio, utilization).
- **No hand-crafted temporal aggregates as inputs** — windows, trends, decay, streaks must be discovered inside the network, otherwise the interrogation step has nothing to extract.
- Current-application features (`train.parquet`) enter **only via late fusion at the network head** (user-confirmed): sequence encoders see history alone, so the behavioral embedding stays a clean interrogation target and insights measure what behavior adds *beyond* the application.

**Free** (implementer's choice, judged only by val AUC): how to organize streams (per-table event streams, calendar-aligned monthly grids, hierarchical per-loan encoders), truncation lengths, time/positional encodings, categorical embedding sizes, normalization. Likely starting point: installments / prior-applications / registry-accounts event streams + a calendar-aligned card/POS/registry-status monthly grid, cached as memmap arrays (~5GB) in `~/.cache/monee_seq_poc/`.

### Architecture & training — free, within two requirements

- **Requirements:** (1) a learned, end-to-end-differentiable sequential **blackbox NN** (the user's acceptance criterion); (2) **late-fusion structure** — sequence encoders → pooled behavioral embedding `h` → head fusing `h` with application features → logit, so all behavior→score influence passes through `h` and the interrogation bundle has a clean target; (3) trainable on the M3 Max in reasonable time.
- **Free:** encoder family (transformer / GRU / TCN / hybrid), depth/width, pooling, stream fusion, loss weighting, optimizer/schedule, seed ensembling. Transformer and GRU variants are both tried early and the better one (by val AUC) kept — at 246K cases the expected gap between them is small (~±0.005 AUC); input coverage and training recipe matter more for reaching 0.78 than encoder family.
- **Gate:** val AUC > 0.78 for the hybrid model. If it stalls: capacity/tuning/ensembling iterations; checkpoint with user if still short.

## Stage 2 — Interrogation (one pass, full bundle)

All on the frozen gated model, val cases only. Interrogation is scoped to the behavioral side: attribution and perturbations operate on sequence inputs, clustering/direction-probing on the behavioral embedding `h` — application features are held fixed as conditioning context.

- **04a Attribution**: Integrated Gradients (captum; CPU fallback if MPS misbehaves) on ~10K stratified val cases; for categoricals, attribute at the embedding layer and sum. Aggregate mean |attribution| by stream → channel → time-offset, split by risk decile. Output: heatmaps + ranked channel/time-region table.
- **04b Perturbation**: edit catalog re-scored over ~5–10K cases, mean Δscore with dose-response curves: cure late payments (all vs last-k), truncate oldest 50%, **shuffle event order** (does ordering matter at all?), flatten utilization trend, inject synthetic delinquency streak at month −2 vs −24, scale payments to 90%, remove recent registry bad statuses, drop most recent prior application.
- **04c Embedding**: pooled pre-head embedding → k-means (k≈8–12 by silhouette) → archetype table (size, default rate, mean raw-sequence profiles per cluster; UMAP figure). Predictive directions via gradient-of-logit-w.r.t.-embedding → PCA; name top directions by regressing against a small interpretable stat set (R² = "named"); low-R² directions → pull extreme cases, inspect raw sequences manually for novel patterns.
- **Output**: `reports/findings.md` + a **curated feature spec of ~20–40 named features**, each with a plain-language definition and provenance (which finding motivated it). This is the "analyst step", applied once as agreed.

## Stage 3 — Tabular evaluation on derived features only

- `05_derived_features.py`: implement the curated spec as pandas aggregations over the raw tables.
- `06_tabular_eval.py`: LightGBM runs (train split, early stop on val), final AUC table on **holdout**:

| Row | Purpose |
|---|---|
| App-features-only LGBM | baseline — what you have today |
| Hybrid sequential model (gated) | ceiling — app features + learned behavior |
| **App + derived-features LGBM** | **headline: how much of the behavioral increment the extracted features capture** |
| Derived-features-only LGBM | diagnostic — standalone strength of the behavioral features |

- Report **gap-closure %** = (app+derived − app-only) / (hybrid − app-only) on holdout, plus LGBM feature importances over the derived set and the insight narrative.
- `reports/final_report.md` ties it together: AUC table, top features with meanings, attribution/perturbation/archetype figures, limitations (one-pass analyst step, monthly-grid reduction, history-less cases).

## Execution order

0. Create conda env `monee_seq_poc`.
1. `01_build_streams.py` (one-time, ~15–30 min incl. 27M-row registry pivot).
2. `02_baseline_lgbm.py` (~15 min).
3. `03_train_seq.py` → iterate until **val AUC > 0.78** (gate); apply fallbacks in agreed order if needed. **Checkpoint with user if the gate still fails after fallback (b).**
4. `04a/04b/04c` → `findings.md` + feature spec (single pass).
5. `05` + `06` → holdout AUC table + `final_report.md`.

## Verification

- Each script prints row counts, split sizes, and AUCs; stream tensors sanity-checked against hand-computed examples for 2–3 known `case_id`s.
- Gate explicitly asserted in `03_train_seq.py` output.
- Holdout used exactly once; the final table separates val and holdout AUCs.
- End-to-end re-run possible via the numbered scripts in order.

## Risks

- **The 0.78 gate applies to the hybrid model** (app features alone ≈ 0.75–0.76 on this kind of data + behavioral lift) — reachable but not guaranteed; user checkpoint if tuning stalls. Separate risk: if the behavioral increment (hybrid − app-only) is small, gap-closure % becomes noisy — absolute AUCs reported alongside.
- ~10–15% of cases have little/no history → predicted near base rate; noted in report.
- One-pass analyst step means no iterative refinement — unclosed gap is reported as "model learned something not yet captured", with the disagreement-case re-interrogation loop listed as future work.
