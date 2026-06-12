# Interrogation Findings — What the Sequential Model Learned

One analyst pass over the frozen, gated hybrid (val AUC 0.7816; behavioral
signal carried entirely by NN sequence-encoder embeddings). Three views:
Integrated Gradients attribution (04a), counterfactual perturbation (04b),
embedding archetypes + direction probing (04c). All on validation cases only;
holdout untouched.

## 1. Attribution — where the behavioral score looks (04a)

IG on 10,000 stratified val cases against the behavior-only head of the
strongest encoder (g3). Figures: `figures/attr_*.png`.

**Stream shares of total attribution:** installments 35.8%, monthly grid
28.2%, registry accounts 18.3%, prior applications 17.6% — every history
table contributes materially.

**Top channels per stream:**

| Stream | Top channels (share of stream) | Reading |
|---|---|---|
| Installments | amount_payment (.27), delay_days (.25), payment_ratio (.16) | payment behavior: how much, how late, what fraction of due |
| Monthly grid | count_installment_future (.30), pos_status_Active (.14), n_pos_loans (.14) | **forward commitment burden** — open loans and scheduled remaining installments — outweighs DPD channels |
| Registry | days_since_credit_opened (.47), amount_credit_sum_debt (.18) | recency of account openings (credit appetite) + external debt level |
| Prior apps | count_payment (.19), days_last_due_1st_version (.16), hour_application_start (.15) | loan terms/maturity structure; application timing |

Recency profile (figures/attr_recency_inst.png): attribution mass
concentrates on the most recent ~10–15 installment events, with a long
informative tail.

## 2. Perturbation — what functional forms it uses (04b)

8,000 val cases re-scored through the **full final ensemble** after raw-unit
edits. Δ = change in predicted default probability.

| Edit | mean ΔP | top-decile ΔP | cases moved >1pp |
|---|---|---|---|
| Cure last 1 / 3 / 6 / 12 / all late installments | −.0005/−.0027/−.0050/−.0072/−.0099 | −.002/−.014/−.028/−.039/−.049 | 2→19% |
| Cure all EXCEPT last 12 | −.0023 | −.0066 | 7% |
| **Inject 3-late streak now** | **+.1039** | **+.1478** | **89%** |
| Inject same streak 18 months ago | +.0090 | +.0094 | 27% |
| Drop oldest half of history | +.0098 | +.0228 | 37% |
| Shuffle event order | +.0019 | −.0091 | 27% |
| Clear registry overdue amounts | −.0028 | −.0137 | 7% |
| Drop most recent prior application | −.0017 | −.0098 | 31% |
| Underpay 10% everywhere / flatten utilization / zero DPD / clear registry statuses | all ≤ .003 | ≤ .006 | ≤ 4% |

**Conclusions:**
- **Recency-discounted delinquency** is the dominant pattern: a recent
  streak is ~11× more damaging than the same streak 18 months back; curing
  the last 12 installments recovers ~80% of the full cure effect. An
  exponential decay with a half-life of roughly 4–6 installments fits the
  dose-response.
- **History depth is protective on its own** — removing old (clean) history
  raises risk. Depth ≠ just absence of delinquency; tenure itself matters.
- **Event ordering carries signal for ~27% of cases** (shuffle moves them
  >1pp) — windowed/trend features are required, plain lifetime aggregates
  are insufficient for that quartile.
- Card/POS DPD and 10% chronic underpayment move the score little —
  consistent with their rarity in this portfolio (overt delinquency is
  thin; the model leans on softer signals).

## 3. Embedding — what concepts it formed (04c)

384-dim concatenated behavioral embedding (g2+g3+g5) on 36,901 val cases.
Figures: `figures/embed_cluster_rates.png`, `figures/embed_umap.png`.

**Archetypes (k=6, default rate 2.4% → 25.3%, a 10× spread):**

| Archetype (by default rate) | n | default | Signature (medians) |
|---|---|---|---|
| Veteran early-payers | 5,468 | 2.4% | pays 10d early, 77mo history, 39 installments |
| Established clean | 10,508 | 4.0% | 8.5d early, 68mo history |
| Newer clean | 9,300 | 7.4% | 9d early but only 49mo history, 14 installments |
| Long-tenure active | 3,127 | 9.1% | 70mo history, 45 installments, slight lateness (6%) |
| Shallow file | 5,996 | 13.6% | 40mo history, 15 installments, 4% late |
| **Thin + stressed** | 2,502 | **25.3%** | only pays 4.7d early, 10% late, 35mo history, 26 installments, **has refusals** |

The gradient is driven by **payment earliness as a continuous signal**
(median days-early separates every tier; overt DPD is ~0 everywhere),
**history depth**, and **refusal history** — not by classic delinquency
counters.

**Direction probing:** the model's primary risk direction in embedding space
correlates 0.80 with the final score, but a 23-stat interpretable dictionary
explains only **39%** of it (ridge h→logit R² = 0.65 overall). Inspecting
the unexplained extremes (raw sequences) revealed three patterns the
dictionary missed:

1. **Refusal bursts with reason codes** — extreme cases carry 8–14 prior
   refusals concentrated in reasons HC / SCOFR / LIMIT, often several on the
   same day: high-frequency rejected credit-seeking.
2. **Heavy external debt on a thin internal file** — e.g. 2–3M registry debt
   (some actively overdue) with zero internal loan history: an interaction,
   invisible to additive stats.
3. Confirmation of the **earliness gradient** — protective extremes pay
   30–60 days early consistently.

## 4. Curated feature specification (52 features as implemented)

Every feature traces to a finding above (provenance in brackets).
Implemented in `src/05_derived_features.py` as plain aggregations over the
raw tables — no model needed at inference time.

**Installment payment behavior** [IG §1; dose-response §2; earliness §3]
- `inst_mean_delay_last6`, `inst_mean_delay_last12`, `inst_mean_delay_all` — signed days (negative = early)
- `inst_max_delay_last12`, `inst_max_delay_ever`
- `inst_frac_late_last12`, `inst_frac_late_all`, `inst_n_late_last6`
- `inst_decayed_delinq` — Σ 1[late]·0.89^(events ago) (half-life ≈ 6 events) [§2 decay]
- `inst_recent_late_streak` — consecutive-late run at the end of history [§2 streak]
- `inst_min_pay_ratio_ever`, `inst_mean_pay_ratio_last6`, `inst_n_severe_underpay` (<50% paid) [§3 extremes]
- `inst_mean_payment_last6_log` [IG amount_payment]
- `inst_n_installments`, `inst_days_since_last_event` [depth/recency]

**History depth & forward burden** [§2 drop-oldest; IG grid]
- `hist_months_since_first_event` (all streams)
- `grid_future_installments_last`, `grid_future_installments_mean12`
- `grid_n_active_loans_last`, `grid_n_active_loans_mean12`
- `pos_dpd_max_12m`, `card_dpd_max_12m`

**Card utilization** [IG; §2 flatten probe (minor)]
- `card_util_last`, `card_util_mean_12m`, `card_util_slope_12m`, `card_balance_last_log`

**External registry** [IG days_since_credit_opened/debt; §2 overdue; §3 thin-file interaction]
- `reg_days_since_newest_account`, `reg_mean_account_age_days`
- `reg_n_accounts`, `reg_n_active`, `reg_n_opened_last12m`
- `reg_debt_total_log`, `reg_overdue_total_log`, `reg_max_overdue_ever_log`
- `reg_debt_per_internal_month` — external debt / (1 + months of internal history) [§3 interaction]
- `reg_n_bad_status_12m`, `reg_n_bad_status_ever`

**Prior applications** [§3 refusal bursts; IG terms]
- `papp_n_apps`, `papp_n_refused`, `papp_refusal_rate`
- `papp_n_refused_last12m`, `papp_days_since_last_refusal`
- `papp_n_reject_HC`, `papp_n_reject_SCOFR`, `papp_n_reject_LIMIT`
- `papp_max_same_day_apps` [burst]
- `papp_mean_term_count_payment`, `papp_days_since_last_decision`

**Thin-file flags** [§3]
- `has_no_internal_history`, `has_no_registry`

## Limitations of this pass

- IG covers numeric channels; event-level categorical fields enter the
  attribution only via grid status-count channels (refusal/reason signal was
  recovered via embedding extremes instead).
- 61% of the primary risk direction's variance remains unnamed even after
  the extreme-case analysis; the derived features approximate it (refusal
  bursts, debt/thin-file interaction) but the gap-closure number in 06 is
  the honest measure of how much was truly extracted.
- One-pass constraint honored: no iterative re-interrogation after seeing
  feature performance.
