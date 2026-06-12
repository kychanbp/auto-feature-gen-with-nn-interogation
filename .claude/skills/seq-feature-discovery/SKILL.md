---
name: seq-feature-discovery
description: >
  Feature engineering from a neural network: train a sequential NN on
  near-raw event/snapshot history, interrogate the frozen model
  (attribution + counterfactual perturbation + embedding analysis), and
  translate what it learned into a small set of named, interpretable
  tabular features — validated by gap-closure against the NN on an
  untouched holdout. Use for any tabular prediction task (credit default,
  churn, fraud, claims, collections, health events) that has event-level
  or periodic-snapshot side tables, when the deliverable is interpretable
  features and insights rather than a deployed neural model. Bundled:
  references/LEARNING_NOTES.md (full worked example with figure-reading
  guide) and references/example_findings.md (findings template).
---

# Feature Engineering from a Neural Network

The NN is a **discovery engine**, not the product. It searches the space
manual feature engineering cannot cover (every variable × window ×
statistic × condition × interaction over time); the interrogation step
reads back what it found; the product is a few dozen named features that
a plain GBM can use. Success is measured, not asserted:

> **Gap closure** = (AUC[static+derived] − AUC[static-only]) /
> (AUC[NN hybrid] − AUC[static-only]), on a holdout scored exactly once.
> ≥ ~90% means the extraction worked; >100% is possible (a GBM on clean
> named features can out-generalize the NN) and does not make the NN
> redundant — it found the features.
>
> **Validity precondition**: the metric is meaningless if the denominator
> is noise. Before interrogating, require the NN hybrid to clear the
> static baseline by a margin outside its noise band on validation
> (bootstrap CI on the AUC delta, or a minimum absolute lift ≈ +0.005).
> If it doesn't, report absolute AUCs, conclude "no extractable sequence
> lift beyond static features," and stop after Stage 2 — never publish a
> gap-closure percentage on a noise denominator.

**Scope**: this playbook as written assumes a **binary outcome** (AUC,
positive-count label budgets, log-prob stacking, risk deciles). For
regression substitute: R²/RMSE-based gap closure, target-bin
stratification, a regression aux head, IG on the predicted value,
perturbation Δ in target units. For multiclass: one-vs-rest or macro AUC,
per-class probe directions and perturbation deltas. The structure of every
stage survives; the metrics change.

## 0. Applicability check (run before committing)

- **Data shape**: a main table (one row per entity, with the outcome) +
  ≥1 side table at event grain (timestamped records) or snapshot grain
  (entity × period). Joinable keys. If there is no temporal/relational
  side data, this skill does not apply — do ordinary tabular modeling.
- **Label budget**: supervised embeddings need roughly ≥5–10K positive
  outcomes. Below that, switch the encoder training to self-supervised
  (next-event / masked-event prediction) and accept weaker, task-agnostic
  concepts — the interrogation stages still apply.
- **Plausible sequence signal**: domain reason to believe *when/how*
  things happened matters beyond lifetime totals (recency, trends,
  streaks, tempo). If aggregates plausibly suffice, a cheaper check is a
  GBM on naive aggregates first.
- **Compute**: one GPU-class device (or patient CPU); event tables in the
  1M–100M-row range are fine with the array-caching design below. For
  very high-frequency streams (e.g. telecom CDRs, thousands of events per
  entity), a disclosed fine-grained binning to a periodic snapshot grid —
  bin width well below the hypothesized signal timescale — is a legitimate
  forced representation choice, parallel to the cross-sectional reduction
  in contract item 2.
- **Recurring prediction units**: if the prediction row can recur per
  underlying entity (patient with many admissions, policyholder with many
  claims, subscriber with many renewal windows), splits MUST be
  group-aware — all rows of one underlying entity in a single split —
  composed with the time-based split below. Random row-level splits put
  near-duplicate histories in train and holdout (classic group leakage)
  and inflate both the NN ceiling and gap closure.
- **Prediction-time anchoring (leakage screen)**: outside curated
  competition data, define a per-row prediction timestamp and hard-filter
  every side-table event to strictly before it; screen out columns
  populated at or after outcome determination (settlement amounts,
  investigation flags, the outcome encounter itself, retention-desk
  contacts triggered by the churn being predicted). This is
  representation knowledge — explicitly permitted by contract item 3 —
  not hypothesis-search contamination. Treat an implausibly high val AUC
  as a leakage alarm, not a success.

## Core contract (the integrity of the method — do not violate)

1. **No hand-crafted temporal aggregates as NN inputs.** Only "unit
   fixes" alongside raw columns: two timestamps → a duration, two amounts
   → a ratio, missing → a flag, ID change → a boundary marker. Windows,
   decays, trends, counts-over-time are what the NN must discover —
   feed them in and the interrogation has nothing to find.
2. **Cross-sectional reductions are allowed, temporal ones are not.**
   If grain is (sub-entity × period) and the encoder needs one vector per
   period, summing/maxing across concurrent sub-entities is a forced
   representation choice: disclose it (it loses sub-entity identity
   across periods; a hierarchical per-sub-entity encoder is the upgrade).
3. **Human knowledge may enter representation and naming — never the
   hypothesis search.** Probe statistics are a ruler, not an ingredient
   (never NN inputs; they bound what can be *named*, not *discovered*,
   and a poor vocabulary fails visibly as a low probe R², not silently).
4. **Three-way split** (e.g. 70/15/15, stratified, fixed seed). All
   selection on validation. Scalers/vocabularies/caps fitted on the train
   split only. Holdout scored once, at the end. **When observation dates
   span a meaningful period, make the holdout (ideally validation too)
   out-of-time** — split by observation date, not at random; churn,
   fraud, and clinical data all drift. Report in-time vs out-of-time AUC
   for the Stage-5 rows, and sanity-check perturbation-derived constants
   (decay λ, window sizes) on the OOT period before shipping them — they
   may encode one period's regime. Compose with group-aware splitting
   when prediction units recur (Stage 0).
5. **Iterate freely against validation; the holdout boundary is sacred.**
   Interrogation is cheap (the model stays frozen) — loop until the
   features match the NN (Stage 4b). Judge progress by the val *gap to
   the NN* (a relative target resists soft val-overfitting); consider a
   fresh fold if rounds become many.

## Stage 1 — Raw tables → stream arrays

- **One stream per side table.** Event tables: flatten per entity, sort
  by event time, cap length at ~the 99th percentile of events-per-entity
  (drop toward the 95th only when array memory forces it — size =
  entities × cap × channels in float16; always report the % of entities
  truncated), keep the MOST RECENT events, left-align, store true lengths
  (masks). Snapshot tables: a fixed calendar grid of
  period-vs-observation-date, zeros when inactive.
- **Every non-ID column becomes a channel** — no human column selection.
  Numerics scaled; categoricals → integer codes for learned embeddings
  (PAD=0, UNK=1, vocab from train split). Convert sentinel codes (e.g.
  365243-style "n/a" values) to missing; add per-event missing-count
  channels so the model can tell true zeros from imputed ones.
- **Scaling** (NNs need it; GBMs don't): choose the transform per channel
  *family*. Heavy-tailed amounts/counts:
  `scaled = clip( sign(x)·log1p(|x|) / q99 , ±5 )`, q99 = 99th pct of the
  logged values on train rows. Approximately-normal measurements (labs,
  vitals, rates — where zero may be out-of-support): robust standardize
  (median/IQR) instead — the log map is for skew, not a universal.
  Calendar columns: divide by the column's native time unit (365 for
  day-grained offsets), then the robust divide. Persist all scales/vocabs
  to a meta file — the interrogation must convert back to raw units.
- **MANDATORY post-build audit** (scaling bugs are silent — they cap,
  constant-ify, or binarize while training proceeds at plausible AUCs).
  For every channel of every built array check: `nunique()`,
  clip-saturation %, constant/all-zero columns. The three real failure
  modes to look for:
  1. calendar channel clipped to a constant (a ±5 clip after /365 deleted
     *age* for every entity in the worked run);
  2. q99 = 0 for channels zero in >99% of rows → degenerate divisor
     binarizes real magnitudes (fix: fall back to max |slog| of NONZERO
     values);
  3. snapshot-grid scales fitted on "any-channel-active" cells get
     deflated by other channels' zeros (fix: per-channel nonzero cells).
- Write an independent `verify()` re-deriving a few entities from raw
  tables via a different code path; assert lengths and spot values.
- Cache as float16/int16 memmaps OUTSIDE cloud-synced folders
  (`~/.cache/...`). Builder must be stage-resumable, with `--force`.

## Stage 2 — Train the hybrid

```
stream arrays ─► per-stream encoders ─► stream summaries (+presence flags)
              ─► mixing layer ─► bottleneck embedding h (~128 dims)
h ─► aux head (h only) ─► behavior-only score      [training device + IG target]
h + static features ─► main NN head ─► NN score    [late fusion]
frozen h + raw static cols + log(NN prob) ─► GBM fusion ─► FINAL score
```

- **Encoders**: GRU and small transformer behind one flag; try both,
  keep the val-AUC winner (GRUs often win on short noisy event streams;
  expect ≤ ±0.005 AUC between families — input coverage and training
  recipe matter more). Pooling: concat last-state + masked-mean +
  attention-pool. Empty streams → learned empty-vector + presence flag.
  Defaults that worked (one run's observations, not laws): d 128–256,
  2 layers, dropout 0.1–0.2, AdamW lr ~7e-4 with brief warmup, batch
  ~1024. Early-stopping policy, stated so two agents stop the same way:
  patience ~8–10 epochs on val AUC with a small min-delta, restore
  best-val weights, hard cap ~60 epochs.
- **Late fusion is non-negotiable.** Static features touch only the
  head, so ALL sequence-derived influence flows through `h` — the one
  well-defined object to interrogate. Mixing static features in earlier
  entangles them into `h` and the embedding analysis returns things
  already known from the static table.
- **Expect the shortcut failure**: plain training stalls near the
  static-only baseline (the head leans on easy static features; encoders
  under-train). Counter with (a) an **auxiliary head** predicting the
  outcome from `h` alone, loss weight 0.5–1.0 — also your behavior-only
  AUC meter and later the attribution target — and (b) **modality
  dropout**: zero the static vector for ~20% of training rows. Optionally
  pretrain a few epochs on the aux loss alone.
- **Expect the NN-fusion ceiling**: MLP heads are mediocre at flat
  tabular data. The reliable gate-passer: freeze `h`, train a GBM on
  [raw static columns + h columns + log(NN prob)] (stacking — each h
  number is literally a GBM column; trees then build the cross-source
  interactions the MLP missed). Then train 3–5 encoder variants
  (architectures × seeds — different random inits give usefully
  decorrelated embeddings), build fusion GBMs on small embedding subsets
  (too many h columns dilutes: column subsampling starves the static
  side), and rank-average the best few fusions.
- Selection on validation only; print an explicit PASS/FAIL gate line if
  a target was set. Expect ≤ ±0.005 AUC between encoder families (one
  run's observation — input coverage and training recipe mattered more).
- **Terminal failure branch (gate before Stage 3).** Proceed to
  interrogation only if (a) behavior-only (aux) val AUC is meaningfully
  above 0.5 AND (b) the hybrid clears the static baseline by the
  noise-band margin from the gap-closure precondition. On failure, in
  order: re-run the Stage-1 audit (silent scaling bugs are the #1 cause —
  they were here); raise aux weight / add aux-only pretraining epochs; try
  the other encoder family and longer caps; check coverage (what % of
  entities have any history at all). If behavior-only AUC still hovers at
  ~0.5, the sequences may genuinely carry no signal beyond the static
  table for this outcome: report that as the finding — it is a legitimate
  and valuable result — and stop.

## Stage 3 — Interrogate the frozen model

Three tools, three questions, three mechanisms — and they deliberately
run on different machinery so their agreement is evidence:

| Tool | Question | Mechanism | Runs on |
|---|---|---|---|
| Integrated Gradients | **where** does it look? | gradients | the AUX head of the representative model (= highest behavior-only val AUC; differentiable, pure-sequence path — the GBM head has no gradients) |
| Counterfactual perturbation | **what functional forms?** | re-scoring edited inputs | the FULL final ensemble (no gradients needed) |
| Embedding analysis | **what concepts?** | clustering + regression | concatenated `h` of the encoder models that dominate the winning fusions (may be a subset of the ensemble) |

**3a. Attribution (IG).** Manual IG is ~20 lines: interpolate inputs from
a neutral baseline, accumulate gradients of the aux logit, multiply by
(input − baseline); 10–16 steps over ~10K stratified val entities.
**Choose the baseline per channel**: all-zero works where raw zero means
absence (payments, amounts, counts — the money/count case); for channels
where zero is out-of-support (labs, vitals, rates), use the per-channel
train median in scaled space or the PAD-event baseline, otherwise IG
rewards a channel merely for containing a living-patient value.
**Categoricals**: run IG through the embedding lookup — interpolate the
embedded vectors from the PAD-embedding baseline and sum |IG| over
embedding dims per channel/step — essential in domains where codes carry
the signal (diagnoses, call types); 3c remains a complement, not the sole
recovery path. Aggregate |IG| per stream
(shares), per channel (rankings), and per time-position-from-end —
produce the **forgetting curve for every stream**; different sources earn
different decay rates, which uniform manual windows would flatten.
Magnitude only (signs come from 3b); correlated channels split credit —
read them as blocks.

**3b. Perturbation.** Edit real entities' arrays in RAW units (invert the
saved scales), re-score through the full system, and report per edit:
mean Δscore, top-risk-decile Δ, and **% of entities moved beyond a
threshold scaled to the base rate** (e.g. a relative odds/score change of
10–20%, or Δ > a fixed fraction of base rate — the worked run's ">1pp"
was tuned to an ~8% incidence and would read everything as null at 1%
fraud rates and everything as structural at 30% churn rates; rescale
before granting any licensed omission). The %-moved stat matters because
means hide sign-cancelling edits. Design edits in FAMILIES, each
answering a question; the catalog generalizes across domains:

| Family | Question answered |
|---|---|
| Cure/remove adverse events, last-k staircase (k = 1,3,6,12,all) | recency vs count; the dose-response yields a decay constant |
| Cure all EXCEPT the recent window | do old events alone matter? |
| Inject a synthetic adverse streak now vs far in the past | damage magnitude and its half-life |
| Delete the oldest half of history | is tenure/history-depth itself protective? |
| Shuffle event order, values unchanged | does sequence order carry signal beyond aggregates? |
| Flatten a trending channel to its mean | level vs trend |
| Zero a suspect channel group | does that group matter at all? (nulls → licensed omissions) |
| Drop the most recent major event | weight of the latest episode (watch for sign flips by event type) |
| Engagement-style domains (churn, usage): widen inter-event gaps / shift recent activity into the past (simulate dormancy); scale usage volumes down X% (simulate decline) | when *absence* of events is the risk signal, removal-edits invert sign — the strongest signal may be what stopped happening |

Edits must stay physically plausible. Effects are *within-model*
sensitivities — exactly right for feature engineering, never to be quoted
as real-world causal claims.

**3c. Embedding analysis.** Two INDEPENDENT branches on `h`:
- *Clustering (types)*: k-means; pick k by stability across seeds and
  subsamples rather than silhouette alone (silhouette routinely
  degenerates in 100+-dim embeddings — favors k=2 or decays
  monotonically; clustering a PCA-reduced space, or GMM/HDBSCAN, are
  legitimate variants). Profile clusters with RAW-unit stats and
  **observed** outcome rates, with binomial CIs on the rates — gate on
  CI-separated rates, scaled to the base rate. This doubles as the
  validity gate for `h` (outcome-flat clusters = suspect embedding).
  Pitfall: profile rare-event channels with incidence (% > 0), never
  medians — a median of a 4%-incidence event is 0 in every cluster and
  proves nothing.
- *Direction probing (gradients)*: ridge from `h` to the final score's
  logit → the main risk/outcome direction (a per-entity index — a
  sub-score). Regress that index on ~20–25 nameable raw-data statistics
  (the domain's current vocabulary, standardized; if no vocabulary
  exists, construct the stats as standard aggregates — mean/max/count/
  recency/slope — of the highest-|IG| channels from 3a): R² = how much of
  the learned concept existing vocabulary expresses. The UNEXPLAINED share is
  the discovery signal — pull entities at the extremes of
  poorly-explained, score-correlated directions and **read their raw
  records manually**; this is where novel patterns surface (interactions,
  categorical patterns IG skipped). Caveats: the probe is linear (R² is
  a lower bound — part of the gap may be interactions of known stats),
  and vocabulary-relative.
- Independence rules: cluster labels are never probe inputs
  (near-circular — both derive from `h`) and never final features
  (assignment would need the NN at inference). Translate cluster
  *contrasts* into raw-data features instead. UMAP for illustration
  only — local neighborhoods are real; axes, distances, gaps are not.

## Stage 4 — Translate findings into features

- Target a few dozen features, each with **provenance** (a feature ×
  {IG, perturbation, embedding} table; see the bundled worked example).
  Triangulated features = high-confidence core; single-source features =
  flag for validator scrutiny.
- Use **measured functional forms**: the decay constant from the
  dose-response (e.g. Σ 1[adverse]·λ^(events ago) with λ from the
  half-life), window sizes from the forgetting curves, signed values
  where a continuous gradient was found (don't floor "days early" at 0).
- Record **directional confirmations** (the perturbation signs) — they
  feed documentation and future monotonicity constraints.
- Record **licensed omissions**: near-zero probes justify skipping whole
  feature families; keep one cheap representative per skipped family as a
  hedge (a null is conditional on this model and this dataset).
- Implement as plain aggregations over RAW tables — **no NN at
  inference**.

## Stage 4b — The convergence loop

1. Round k: interrogate → spec features → implement → fit GBM → measure
   **validation** gap closure.
2. If a gap remains, re-interrogate **targeted at the residual**: rank
   validation entities by |NN score − feature-GBM score| and run the
   tools (and raw-record reading) on the top disagreements — they are
   precisely the entities whose risk the current features cannot
   express. Far more informative per unit effort than another global
   pass.
3. Stop when the val gap closes, two consecutive rounds add < ~0.001
   AUC, or residual disagreements look like noise / static-side effects.
   Keep per-round provenance.

## Stage 5 — Evaluate once

One script, run once, producing four rows on the holdout: static-only GBM
(baseline) · NN hybrid (ceiling; note its val AUC too) · static+derived
GBM (headline) · derived-only GBM (diagnostic — compare to the aux head's
behavior-only AUC to verify the translation lost nothing). Report gap
closure and the number of interrogation rounds.

## Engineering landmines (symptom → fix)

- **lightgbm + torch in one process (macOS)**: import lightgbm BEFORE
  torch or segfault (exit 139) at import; even then OMP can DEADLOCK
  (0% CPU, stack in `__kmp_join_barrier`) → run with `OMP_NUM_THREADS=1`
  or split into separate processes (extract embeddings torch-only, fit
  GBM lgbm-only).
- **Two GPU processes** (e.g. torch-MPS) can crash each other —
  serialize GPU jobs; give analysis scripts a CPU env flag.
- **pandas ≥3**: parquet strings are `str` dtype, not `object` — detect
  categoricals with `not pd.api.types.is_numeric_dtype(col)`.
- **numpy scalars aren't JSON-serializable** — `json.dumps(..., default=float)`.
- **Wait-loop self-deadlock**: `pgrep -f <pattern>` matches your own
  wait-loop's command line — match the worker process pattern or wait on
  output files.
- **Long runs**: background them; monitor with filters that match BOTH
  success and failure signatures (`BEST|GATE|Traceback|Error`).
- **Review before training**: run an adversarial multi-agent code review
  of the array builder + trainer BEFORE long runs — in the worked run it
  found three silent scaling bugs (including deleted age) worth more
  than any architecture change.

## Reporting

- `findings.md`: per-tool findings with numbers → feature spec with
  provenance (template: references/example_findings.md).
- `final_report.md`: AUC table, gap closure, disclosed choices (fusion
  head swap, cross-sectional reductions, caps, rounds), limitations
  (linear probe lower-bound, within-model perturbations).
- Figures: per-stream channel bars + channel×time heatmaps; per-stream
  forgetting curves; annotated perturbation chart (plain-language
  labels, signed colors, % moved on each bar); archetype gains chart;
  UMAP (qualitative only).
- For stakeholders without NN background, write learning notes in their
  domain's language (full worked example bundled at
  references/LEARNING_NOTES.md — translation patterns: neuron = tiny
  scorecard, embedding = multi-dimensional WoE / factor space, probing =
  benchmarking an opaque external score, perturbation = stress-testing).

## Reference pipeline blueprint

Numbered scripts, each standalone and resumable; heavy artifacts cached
outside synced folders:

| Script | Role |
|---|---|
| `01_build_streams.py` | raw tables → splits + scaled padded arrays + meta + verify() + audit |
| `02_baseline_gbm.py` | static-features-only GBM — the status-quo row |
| `03_train_seq.py` | encoders + aux head + modality dropout; arch/width/seed as CLI flags |
| `03b/03c_fusion*.py` | embedding extraction (torch-only process) → GBM fusions → rank-average; frozen manifest |
| `04a/04b/04c_*.py` | IG · perturbation catalog · clustering + direction probing |
| `05_derived_features.py` | findings → named features from RAW tables |
| `06_tabular_eval.py` | the ONLY script that touches holdout; 4-row table + gap closure |

**Calibration anchors** from the worked run (credit default; 246K
entities, 8.1% positives; 13.6M payment events + 3 more streams):
static-only GBM 0.7517 holdout · behavior-only aux head ~0.70 val ·
NN-fusion ceiling ~0.769 val · single GBM-fusion 0.774 → tuned 0.777 →
5-fusion rank-average 0.7816 val / 0.7765 holdout · static+52-derived GBM
0.7771 holdout → **gap closure 102%**. Expect your own numbers to differ;
expect the *shape* of the progression to repeat.
