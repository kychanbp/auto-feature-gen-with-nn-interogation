> **Bundled reference copy.** This document describes the original worked example (the "monee" credit-default POC). File paths like `src/03_train_seq.py` or `reports/figures/*` refer to that project's layout — use them as the blueprint described in SKILL.md, not as resolvable paths in the current repo.

# Learning Notes: Using a Neural Network as a Feature-Discovery Engine

*For a credit-risk professional who knows scorecards, GBMs, and AUC, but has
no background in neural networks or model-interpretation methods. Every
concept is tied to the actual code in `src/` and results in `reports/`.*

**Contents** — 1 The problem and the result · 2 The data · 3 NN fundamentals
from a scorecard starting point · 4 From raw tables to model inputs · 5 The
model, following the data flow · 6 The interrogation toolbox · 7 Where does
human knowledge enter? · 8 From findings to features — the verdict ·
9 Process safeguards · 10 File map · 11 Glossary · Appendix: how to read
every figure

---

## 1. The problem and the result

Behavioral scorecard development has a famous bottleneck. The data is an
application table plus *history* tables — millions of payment events,
monthly balances, bureau records — and to use the history, an analyst
hand-crafts **aggregates**: "mean days past due, last 6 months", "max
utilization ever". The pain is combinatorial: every variable × every window
(3/6/12/24m) × every statistic (mean/max/count/trend) × conditions =
thousands of candidates, weeks of work, and you still wonder what you
missed.

**The idea tested here:** feed the *raw, un-aggregated* history to a neural
network that learns its own internal summaries; then *interrogate* the
trained network to find out what it learned; then translate those findings
into a small set of named, interpretable features. The network does the
searching; the analyst only does the reading.

Three stages, three hard criteria — all met:

| Stage | Criterion | Outcome |
|---|---|---|
| 1. Train a sequential model | validation AUC > 0.78 | **0.7816** |
| 2. Interrogate it — once | findings written down | `reports/findings.md` |
| 3. Rebuild as plain features | how much of the network's edge do they keep? | **52 features recover 102%** of the behavioral lift on untouched holdout |

The punchline up front: a plain LightGBM on application columns + the 52
derived features scores **0.7771** on holdout vs the full neural hybrid's
0.7765 — you can deploy an ordinary tabular scorecard and keep the entire
lift the network discovered.

---

## 2. The data, in familiar terms

| Table | Grain | Risk-speak |
|---|---|---|
| `train.parquet` | 1 row / application | the application-scorecard view: demographics, income, loan amount, external scores. 246K rows, 8.1% bad rate |
| `historical_installment_payments` | 1 row / installment | the repayment ledger: due date, paid date, due amount, paid amount (13.6M rows) |
| `historical_pos_cash_monthly`, `historical_card_monthly` | 1 row / loan / month | monthly account statements: balance, limit, DPD, status |
| `historical_applications` | 1 row / prior application | every previous application, with status (Approved/Refused) and reject reason |
| `external_credit_registry` (+ `_monthly`) | 1 row / bureau account (/ month) | the credit bureau: external accounts, debts, overdue amounts, monthly status codes |

A traditional build collapses the history tables into aggregates. We did
not — the network consumes them almost raw.

---

## 3. Neural-network fundamentals from a scorecard starting point

### 3.1 A neuron is a tiny scorecard

A logistic-regression scorecard computes `score = w₁x₁ + w₂x₂ + … + b` and
squashes it into a probability. One "neuron" does exactly that. A **neural
network** stacks hundreds: layer 1 computes many small weighted sums of the
inputs and bends each through a non-linearity; layer 2 computes weighted
sums *of layer 1's outputs*; and so on. Each layer builds more abstract
intermediate quantities — and nobody designs them; they emerge from
training.

### 3.2 Training = scorecard fitting on steroids

Fitting means choosing the weights — just iteratively, for millions of
them: show the network ~1,000 cases, measure how wrong its probabilities
are (the **loss**; we use the standard log-likelihood / binary
cross-entropy), compute which direction each weight should nudge to reduce
the error (**gradients**, via automatic differentiation —
`loss.backward()` in `03_train_seq.py`), nudge a tiny step (**learning
rate**), repeat. One sweep through the training set = an **epoch**.

Networks memorize noise (**overfitting**) like over-binned scorecards do.
Defenses used here: a **validation split** never used for weight updates,
with training stopped when validation AUC stops improving (**early
stopping**); **dropout** (randomly silencing neurons during training so no
single pathway is over-relied on); **weight decay** (a penalty on the sum of
squared weights — the "ridge" idea, as in regularized logistic regression;
the same idea returns in §6.3).

Splits: **70% train / 15% validation / 15% holdout**, stratified so each
keeps the 8.1% bad rate, fixed seed (`01_build_streams.py`). Validation
drove every decision. Holdout never influenced any choice; its numbers were
produced once (baseline early in `02`, everything else at the very end in
`06`).

### 3.3 Embeddings — learned coordinates for categories

GBMs split on categories natively; networks instead learn an **embedding**:
each category value (reject reason = "SCOFR") gets a small vector of
learned numbers. Similar-behaving categories drift to similar vectors —
think of the model inventing its own multi-dimensional WoE. The same word
recurs at larger scale: *any* learned fixed-length numeric summary is
called an embedding — including the customer-level one at the heart of
this design (§5).

### 3.4 Sequence models — order is information

`mean(DPD)` throws away *when*. Sequence models read events **in order**,
so "clean for two years, deteriorating lately" and "messy long ago, clean
since" — identical aggregates — get different readings. Two families used
(`SeqEncoder`, switchable):

- **GRU** (recurrent): reads events left-to-right carrying a running
  "mental state" each event updates — an analyst scanning a ledger,
  keeping a running impression, with trainable gates deciding what to
  remember or forget.
- **Transformer**: looks at all events at once and learns **attention** —
  how much each event should influence the reading of every other. Strong
  at "this late payment matters because utilization was also rising".

(Empirically the GRUs extracted slightly more signal here; the final
ensemble is GRU-heavy.)

Practicalities: sequences differ in length, so each stream is capped,
shorter histories are **padded** with zeros and a **mask** tells the model
which positions are filler. After reading, the sequence must be compressed
into one fixed-size vector — **pooling**. We pool three ways at once and
let training pick: the *last* state (recency view), the *mean* over events
(distributional view), and an *attention-weighted* average (the model
learns which events deserve weight). The whole reading sub-network — GRU
or transformer plus pooling — is an **encoder**: it turns one stream into
one fixed-length vector.

---

## 4. From raw tables to model inputs

### 4.1 Channels: one number per event, not per customer

In a scorecard table, one customer = one row and each column is a
*feature*. Sequence data has one more dimension: one customer = a **table
of events**, rows in time order, each column describing one aspect of every
event. Those columns are the **channels** (from image models, where every
pixel has red/green/blue channels). One customer's installment stream is
literally a 120 × 9 array — noting the dataset's date convention: dates
are stored as *days relative to the application date*, negative = before
it, so −910 ≈ 2.5 years before application:

| event → | due date | delay (days) | amount due | amount paid | paid/due | … |
|---|---|---|---|---|---|---|
| oldest kept | −910 | −12 | 4,500 | 4,500 | 1.00 | … |
| … | | | | | | |
| latest | −15 | +9 | 4,500 | 2,250 | 0.50 | … |

**Feature = one number per customer; channel = one number per event per
customer.** The model never receives "mean delay last 6 months" — it
receives the delay channel, event by event, and learns what to compute.

### 4.2 The four streams

Channel counts are dictated by each source table's schema — **every non-ID
column enters; no human picks "which columns matter"**:

**Stream 1 — Installments, 120 × 9.** The raw table has only 8 columns
(its richness is 13.6M rows of depth, not width):

| Raw column | Becomes |
|---|---|
| `case_id`, `prior_case_id` | join keys, not value channels |
| due date | channel, raw |
| paid date | folded into **`delay = paid − due`** + an **`unpaid` flag** (lossless: due date + delay reconstructs it) |
| due amount, paid amount | channels, raw; also combined into **`payment_ratio = paid/due`** |
| installment number, schedule version | channels, raw |
| — | **`new_loan` flag**: loans are flattened into one timeline; this marks where a new loan starts |

9 channels = 5 raw + 4 derived, every derived one a *unit fix* (dates → a
duration, amounts → a ratio, missing → a flag, ID change → a marker) —
never a risk hypothesis.

**Stream 2 — Prior applications, 20 × 36.** One event per previous
application, ordered by decision date: 19 numerics (amounts, rates, the
term `count_payment`, dates) + 16 categoricals via embeddings (status
Approved/Refused, **reject reason** — the HC/SCOFR/LIMIT codes that later
mattered — channel, goods category…) + a missing-value counter (the table
is missingness-heavy, including a sentinel 365243 = "n/a" converted to
missing).

**Stream 3 — Bureau accounts, 24 × 16.** One event per external account,
ordered by opening date: 12 numerics (days since opened/overdue/updated,
total credit, current debt, overdue amounts, max historical overdue…) + 3
categoricals + a missing counter. "What does the rest of the market see."

**Stream 4 — The monthly grid, 97 × 41.** Card/POS statements and bureau
status codes are *monthly snapshots*, so they form a fixed calendar: one
row per month, −96…0 relative to application, same for everyone (inactive
months = zeros). A customer can hold several loans at once, so each month
is a **portfolio view across concurrent loans**: summed balances, limits,
drawings; max DPD (card and POS separately); counts of open loans and of
loans per major contract status; scheduled remaining installments
(`count_installment_future` — later attribution's #1 grid channel); bureau
accounts counted per status code (a lossless tally); one unit fix,
`utilization = total balance / total limit`.

*Aren't those sums/maxes/counts "derived features"?* They are aggregations
— but **cross-sectional** (across loans, within one month), not
**temporal**. What this POC forbids as input is aggregation *over time*
(windows, decays, "max DPD last 12m"): that search space stays entirely
with the model — the grid still presents 97 separate monthly values. The
merge is forced by shape (the raw grain is loan × month; a sequence model
needs one vector per month; people hold three cards at once). Judgment in
the operators is minimal — sums are the literal portfolio total, status
counts are lossless — except max-of-DPD, a real if conventional choice.
What's genuinely lost is **loan identity across months** (is this month's
60-DPD loan last month's 30-DPD one?). That is the single representation
choice beyond unit fixes, disclosed in the findings; a per-loan
hierarchical encoder is the noted phase-2 upgrade. Stream 1, by contrast,
is *not* reduced — every payment event survives.

### 4.3 Sequence caps — why 120 here but 20 there

Networks need rectangular arrays, so each stream has a cap; shorter
histories are padded, longer ones cut **keeping the most recent events**.
The caps were read off the actual length distributions, not chosen by risk
judgment — the installment cap (120) sits just under the 95th percentile
(truncating ~6% of customers), the others at or above the 99th:

| Stream | median events/customer | 95th pct | max | cap |
|---|---|---|---|---|
| Installments | 25 | 131 | 372 | **120** |
| Prior applications | 4 | 13 | 77 | **20** |
| Bureau accounts | 4 | 14 | 116 | **24** |
| Monthly grid | — | — | — | fixed −96…0 |

The difference is just event frequency: a ledger generates an event every
month per loan; people rarely *apply* — 20 applications covers ~99% of
customers in full. Caps also control memory (the installment array alone is
246,008 × 120 × 9 numbers). Keeping the recent end was a build-time
judgment the interrogation later validated (§6.2). Tenure survives the
cut: the due-date channel of kept events still shows how far back history
reaches.

### 4.4 Scaling — and three silent bugs

A GBM only asks ordering questions ("balance > 41,300?"), so units never
matter. A network computes weighted sums and learns by small nudges — feed
it `2,400,000` next to `0.13` and training destabilizes. So every numeric
channel is squeezed into a comparable range:

```
scaled = clip( sign(x)·ln(1+|x|) / q99 , ±5 )
```

- the **log** tames money's multiplicative nature (100K vs 1M is the
  interesting contrast, as with log-income); the signed form keeps
  early-vs-late delays distinct and maps 0 → 0;
- **q99** = the 99th percentile of the logged values, **fitted on the
  training split only** — it is a fitted parameter, like a WoE bin
  boundary; fitting on the full sample would be leakage;
- the **±5 clip** caps freak values (reached only at 5× the 99th
  percentile) and lets arrays live in half-precision.

Calendar channels go through ÷365 before the same robust divide (so
findings can convert back to real time units); bounded ratios pass through
the same log map with the divisor pinned to 1 (a fixed monotone transform,
no fitted parameter); grid utilization and categorical codes are
untouched; all fitted scales are saved so the interrogation reports in
raw units. A useful by-product: raw 0 = padding =
imputed missing = scaled 0, so "all zeros" reads as *typical / nothing
happened* — which is exactly the neutral baseline Integrated Gradients
needs (§6.1), and why missing-count channels exist (to distinguish true
zeros from imputed ones).

**Three review-caught bugs lived in this layer — all silent.** (1) Date
channels first got ÷365 then the ±5 clip — i.e. clipped at five *years* —
so every applicant's age collapsed to a constant −5.0: **age was deleted**
while the model trained happily at plausible AUCs. (2) For channels that
are zero in >99% of rows (bureau overdue amounts: rare but spanning 9 to
3.7M), q99 is exactly 0; the degenerate divisor slammed every nonzero
value into the clip — a rich amount became a yes/no flag (fix: fall back
to the max over nonzero values). (3) Grid scales were first fitted over
months where *anything* was active, drowning sparse channels in other
streams' zeros (fix: fit each channel on its own nonzero cells). Moral for
builders and validators alike: **scaling bugs don't crash — they cap,
constant-ify, or binarize inputs quietly.** Auditing `nunique()` and
clip-saturation of the *transformed* arrays is a five-minute check worth
more than any architecture tweak.

---

## 5. The model, following the data flow

The single most confusion-prone aspect of this design is that several
distinct objects all get called "embeddings" or "heads". Here is the full
cast, in the order data flows through them:

| # | Object | Shape per customer | What it is |
|---|---|---|---|
| 1 | Category embeddings | ~2–16 numbers per categorical value (half the vocabulary size, capped at 16) | learned WoE-like codes, at the input |
| 2 | Four **encoders** | — | the sequence-reading sub-networks (GRU/transformer + pooling) |
| 3 | Four **stream summaries** | `d` numbers each (encoder width: 128/192/256 by run) | each encoder's output |
| 4 | **Mixing layer** | — | small network blending the four summaries + 4 presence flags |
| 5 | **Behavioral embedding `h`** | **128 numbers, always** | the customer's behavior summarized — the heart of the design |
| 6 | **Aux head** | 1 score | predicts default from `h` *alone* |
| 7 | **Main NN head** | 1 score | predicts default from `h` + app features ("late fusion") |
| 8 | **LGBM fusion head** | 1 score | trees on [raw app columns + `h` columns + NN scores] — the production head |

```
installments ─► encoder ─┐
prior apps   ─► encoder ─┤  4 stream summaries (+ presence flags)
bureau accts ─► encoder ─┤        │
monthly grid ─► encoder ─┘        ▼
                            mixing layer
                                  │
                                  ▼
                  h — behavioral embedding (128 numbers)
                       │                      │
                       ▼                      ▼
                  aux head            main head ◄── app features
              (behavior-only           (late fusion)
                  score)                    │
                                            ▼
                                       P(default)
   ── after training, h is frozen ──
   raw app columns + h columns + NN scores ─► LightGBM ─► final score
```

### 5.1 Encoders → stream summaries

Each stream gets its own encoder (§3.4); its output is that stream's
summary. Note the width `d` is the *encoder* dial — 128 in some runs,
192/256 in others — and is **not** the same thing as the 128 of `h` (they
coincided in some runs, which invites the mix-up; in run g3 the encoders
were 192-wide and `h` was still 128).

### 5.2 Mixing layer → the behavioral embedding `h`

The four summaries are laid side by side with four **presence flags** (any
installments at all? prior apps? bureau records? card/POS activity?), and
a small mixing network compresses them to **`h`: 128 numbers that
summarize everything the model knows about this customer's behavior.**
Two things the mixer buys beyond compression: **cross-stream concepts**
("heavy external debt *and* thin internal file" spans two streams — no
single encoder can represent it), and **honest thin files** — a customer
with no credit cards gets a learned "empty-stream" vector plus a flag, so
they're *described as thin-file* rather than undefined (thin-file duly
emerged as one of the model's risk concepts).

**Does training need the default label?** Yes — the whole chain trains
end-to-end against one error signal: how wrong the predicted default
probability was. The label is a *target*, never an input (it appears in
the loss, never as a feature — that would be leakage); backpropagation
pushes the error into every encoder weight, so the installment encoder
learns to notice lateness only because noticing it reduced
default-prediction error. `h` is therefore a **default-flavored** summary
— which is exactly why its clusters later come out ordered by default
rate. (The label-free alternative — **self-supervised** pretraining:
predict the next event or reconstruct masked ones — yields general-purpose
embeddings that transfer across tasks; the right tool when labels are
scarce. With ~20K defaults and one task, task-supervised wins.)

**Why 128?** A dial, not theory: wide enough to hold distinct concepts
(recency-weighted delinquency, tenure, earliness, refusal behavior…),
narrow enough to estimate from ~14K training-split defaults (a scorecard
on 14K bads doesn't carry 400 characteristics either) and to stay good
food for the downstream LGBM (512 concatenated dims measurably diluted
fusion). 64–256 is the conventional band; 128 is the boring middle.
Evidence it wasn't binding: behavior-only AUC stalled at ~0.70 across
encoder widths 96–256, and only a handful of the 128 directions carry
score signal (§6.3). Not formally swept — disclosed.

### 5.3 The two NN heads and the training tricks

Plain end-to-end training failed instructively: validation AUC stalled
~0.767, barely above the app-only LightGBM (0.763). Diagnosis: the head
leaned on the easy app features (the "shortcut") and the behavior encoders
under-trained. Two counter-measures:

- **Auxiliary head** — a second output that must predict default from `h`
  *alone*; its loss is added to the main loss, forcing behavior to become
  predictive by itself. Side benefits: a "behavior-only AUC" benchmark
  (~0.70) and, later, the differentiable target for attribution (§6.1).
- **Modality dropout** — 20% of training cases have their app features
  zeroed, so the model cannot always count on the shortcut.

### 5.4 The pragmatic final step: a LightGBM head and an ensemble

Even with the tricks, the NN's own fusion topped out ~0.769 — neural nets
are simply mediocre at flat tabular data, where GBMs shine. So: keep the
NN encoders as the behavior reader, **freeze `h`, and replace the fusion
head with LightGBM** trained on [raw app columns + the 128 `h` columns +
the NN's score]. Feeding one model's outputs to a second model is
**stacking**. Mechanically, each `h` number becomes a *literal column* —
`hg3_17` sits next to `income`, trees split on it like any feature,
including jointly with app features ("for low-income applicants, high
`hg3_17` matters"); that cross-source tree interaction is what the small
neural head (an **MLP**, multi-layer perceptron — a plain stack of §3.1
layers) was bad at, and the swap jumped validation AUC to 0.774. Then several
encoder variants were trained (different architectures and random
**seeds** — weights start random, so each seed lands on a usefully
different model), fusion LGBMs built on different embedding subsets, and
the five best **rank-averaged** (predictions → ranks → average; a robust
way to blend differently-calibrated models): **0.7816, gate passed.**

Two integrity notes. First, behavioral signal still flows *only* through
learned embeddings — the plumbing changed after `h`, never before it.
Second, the `h` columns are individually meaningless (`hg3_17` has no
name; concepts spread across *combinations*), so LGBM feature importances
over them are not insight — extracting meaning from `h` is §6's job, with
tools built for combinations.

| Head | Reads | Trained | Role afterwards |
|---|---|---|---|
| Aux (MLP) | `h` only | jointly with NN | behavior-only benchmark; attribution target |
| Main (MLP) | `h` + app vector | jointly with NN | its score recycled as a stacked LGBM column |
| LGBM fusion | app + `h` columns + NN scores | after, on frozen `h` | the production, gated score |

All the dials, and what changing them costs: encoder type/width/depth,
learning rate, aux weight, dropout etc. are CLI flags of `03_train_seq.py`
(retrain ~20–40 min); `h_dim=128` is a constructor default (3-line edit +
retrain); sequence caps and the grid window live in `01_build_streams.py`
(rebuild arrays + retrain); fusion params and embedding subsets live in
`03b/03c` (minutes, no NN retraining). The layering is deliberate: cheap
experiments never force the expensive steps to rerun.

---

## 6. The interrogation toolbox

The heart of the POC: three independent methods on the *frozen* model,
validation cases only. They ask different questions and run through
different machinery — **gradient tools on the differentiable path,
simulation tools on the full tree-headed system, geometric tools on `h`**:

| Tool | Question | Mechanism | Target |
|---|---|---|---|
| Attribution (6.1) | **where** does it look? | gradients | aux head (differentiable) |
| Perturbation (6.2) | **what patterns** does it use? | re-scoring edited inputs | full final ensemble |
| Embedding analysis (6.3) | **what concepts** has it formed? | clustering + regression on `h` | the embedding itself |

Since §5.4 ended with a five-fusion ensemble over four encoder models, pin
down which artifact each tool touches: **attribution** runs on one
representative model's aux head (g3, the strongest behavioral extractor);
**perturbation** re-scores through the *entire* final ensemble;
**embedding analysis** uses the `h` vectors of the three encoder models
that dominate the winning fusions (g2, g3, g5), concatenated — each `h` is
128 numbers, so the analyzed space is 3 × 128 = 384-dimensional.

### 6.1 Attribution / Integrated Gradients — *where?*

**Intuition.** A scorecard decomposes any score into per-characteristic
points. A network has no points table, but calculus supplies one: the
**gradient** of the output with respect to each input cell is that cell's
local sensitivity, computable for all cells at once (the same machinery as
training). Raw sensitivity can mislead when the model is *saturated* —
like a top-binned characteristic: once utilization is in the highest bin,
another 10pp moves the points by nothing, though utilization clearly
mattered. **Integrated Gradients (IG)** fixes this: define a neutral baseline
(all-zero sequences = "typical / nothing happened" — see §4.4 on why zero
means that), walk gradually from baseline to the real case, and accumulate
sensitivities along the path. The result is a per-cell **contribution**
that provably sums to (real score − baseline score) — a decomposition, not
a heuristic.

**What exactly is attributed, against what.** The target is the **aux
head's behavior-only score** — necessarily, because the production head is
LightGBM and trees have no usable gradients. The attributions land on the
**raw input cells**: gradients flow backwards *through* `h` and the
encoders to the (event × channel) level. They do not stop at `h`, because
attribution is only useful where things have names — "installment −3's
delay" is actionable; "`h₁₇` contributed 0.4" is not. (Categorical
channels are skipped — IG needs continuous inputs; their signal is
recovered by §6.3 instead.)

**Findings** (10,000 stratified validation cases; figures in the
Appendix): installments carry 36% of total attribution (then grid 28%,
bureau 18%, prior apps 18%); within installments, payment amounts and
delay-days dominate, concentrated in the most recent ~10–15 events; the
grid is read as a *current snapshot* — almost all its attribution sits in
the last ~12 months, led by scheduled-future-installments; bureau signal
is 47% concentrated in one channel — *how recently accounts were opened* —
bright across the whole account portfolio; prior-application attribution
decays slowly (few events, each weighty). Each stream got its own
forgetting curve — nuance a uniform "last 12 months" window would flatten.

**Limit:** attribution says *where*, not *what function* (level? trend?
streak?). That's the next tool's job.

### 6.2 Counterfactual perturbation — *what form?*

Stress-testing, applied to the model: take 8,000 real validation cases,
surgically edit their histories, re-score through the **full frozen
system** (NN → `h` → LGBM head — no gradients needed, so the tree head is
no obstacle), and record ΔPD per case. Each edit is a designed question;
read families of bars, not single bars (full per-edit dictionary in the
Appendix):

| Edit family | Question | Answer (top-decile ΔPD) |
|---|---|---|
| Cure last 1/3/6/12/all late payments | recency or count? | −0.2/−1.4/−2.8/−3.9/−4.9pp — curing the last 12 captures ~80%: **strong recency discounting** |
| Cure all *except* last 12 | how much do old sins alone matter? | −0.7pp — nearly forgiven |
| Inject a 3-late streak now vs ~18 events earlier (≈18 months for a single monthly loan) | how fast does damage fade? | **+14.8pp vs +0.9pp** — an order-of-magnitude decay (full-sample means +10.4 vs +0.9, ~11×) |
| Delete the *older* half of history | is tenure protective per se? | +2.3pp — **yes**, losing clean old history raises risk |
| Shuffle event order, same values | does order matter at all? | mean ≈ 0 but **27% of cases move >1pp** — order matters for a quarter of the book |
| Statement-DPD zeroing / 10% chronic underpay / utilization-trend flattening | classic suspects? | all ≤ 0.6pp — *not where this book's signal lives* |
| Clear bureau overdue amounts | bureau magnitudes? | −1.4pp — moderate |
| Drop the most recent application | latest episode? | mean −1.0pp but 31% move — sign flips with the application's *status* |

These answers are **functional forms** — directly buildable ("recency-
discounted delinquency, half-life ≈ 5–6 installments"). Two readings to
respect: the *asymmetry* (one fresh streak outweighs erasing an entire
delinquency record — the model punishes new bad behavior far more steeply
than it rewards remediation, like human underwriting), and the caveat that
all effects are **within-model** — what the model uses, not real-world
causality, which is exactly right for reverse-engineering features but
wrong for customer-behavior claims.

### 6.3 Embedding analysis — *what concepts?*

`h` makes every customer a point in a "behavior space" (here 384-dim:
three models' embeddings concatenated). Two **independent** analyses run
on it — neither feeds the other, which is what makes their agreement
evidence.

**(a) Clustering = the model's own segmentation.** k-means groups nearby
points; the model was never told to segment, yet customers it considers
similar sit together. Six clusters emerged — call them **archetypes** —
whose *observed* default rates span **2.4% → 25.3%**. Profiling them is
where it gets interesting: median statement-DPD ≈ 0 in *every* archetype.
**That's not a contradiction of the 10× spread — it's the finding.**
Overt DPD is so rare here (~4% of customers have any in 12 months; **92%
of eventual defaulters have none**) that every group's *median* is
mechanically zero and no DPD rule could stratify the book. The separation
comes from soft gradients: *how early* people pay (safest archetype ~10
days early, riskiest ~5), the share of mildly-late payments (0% vs 10%),
*tenure* (77 vs 35 months), and *refusal history*. A
"payment-earliness × tenure" segmentation no delinquency counter can see.

**(b) Direction probing = naming the model's axes.** A "direction" is a
weighted recipe over the 384 coordinates — one derived index per customer,
structurally a sub-score. The main risk-bearing one is found by **ridge
regression from `h` to the model's own score** (the coefficients *are*
the direction): the index tracks the score at correlation 0.80, and the
regression's R² = 0.65 (the remainder = app features, which live outside
`h`, plus the tree head's nonlinearity). Then the probing step: regress
that index on **23 nameable statistics** built from raw data (mean delay,
utilization, refusal counts, tenure…). If you've ever benchmarked an
opaque bureau score against in-house characteristics, this is the same
exercise aimed at your own network's internal axis: R² = how much of the
concept your vocabulary expresses. **Ours: 39%.** The unexplained 61% is
the gold — the model knows something we had no name for — so you pull the
customers at the extremes of the poorly-explained direction (its R² is so
low that its extremes are dominated by whatever the vocabulary missed) and
**read their raw files like an underwriter**. That step surfaced two patterns the stat
list missed: **refusal bursts** (8–14 prior refusals, several same-day,
reject reasons concentrated in HC/SCOFR/LIMIT) and **large external debt
on a thin internal file** (an interaction — either alone is mild).

Caveats that keep the probe honest: it is *linear*, so 39% is a lower
bound (part of the gap can be interactions of known stats — debt-on-thin-
file was exactly that); the R² is vocabulary-relative; coefficient reading
inherits collinearity caveats.

**Why both (a) and (b)?** Opposite blind spots. Clustering is local and
nonparametric — it finds *types*, pockets, conjunctions (the thin-file
island) that no straight axis represents; probing is linear and global —
it finds *gradients* and quantifies the novelty gap, which clusters
can't. Clustering also doubles as the validity gate: its default-rate
staircase uses actual outcomes, so a risk-flat clustering would have
flagged the embedding as meaningless before any probing was trusted. They
contributed different features (earliness and tenure from cluster
profiles; refusal bursts and the debt interaction from probe extremes).
And they never feed each other — cluster labels are *not* probe stats
(near-circular: both derive from `h`) and *not* final features (assigning
a cluster needs the NN at inference). Independence is what makes their
agreement — ordered clusters, smooth risk gradient, one dominant
direction — count as cross-validation.

---

## 7. Where does human knowledge enter?

A fair recurring challenge: at several points the pipeline visibly uses
analyst knowledge. Doesn't that defeat "the network does the searching"?
The resolution is one principle applied consistently:

> **Human input is permitted in *representation* and *naming* — never in
> the hypothesis search over temporal risk patterns, which is what the POC
> set out to automate.**

The instances, and why each is safe:

| Where | Human input | Why it doesn't contaminate the search |
|---|---|---|
| Unit fixes (§4.2) | delay, ratio, utilization, flags | canonical re-expressions, not hypotheses; raw columns enter alongside them |
| Sequence caps (§4.3) | 120/20/24 | read off length percentiles, not risk judgments |
| Grid reduction (§4.2) | sum/max/count across loans | cross-sectional (forced by shape), not temporal; the time axis stays unrolled |
| Probe statistics (§6.3b) | the 23 nameable stats | a **ruler, not an ingredient** — never model inputs; they bound what can be *named*, not what can be *discovered*; a poor vocabulary fails visibly as low R², not as silent error |
| Extreme-case reading (§6.3b) | analyst pattern recognition | the deliberately human step — translation into human language requires a human |
| The 52 features (§8) | everything | the *deliverable is* human-named features; the question was never "no knowledge", but "who did the searching" |

And the system-level backstop that disciplines all of it: the **gap-closure
number**. If the naming had missed real signal, the derived features would
have fallen measurably short of the hybrid on holdout. They didn't (102%).

---

## 8. From findings to features — the verdict

Each finding became one or more **named features with provenance** — an
audit trail, the same discipline as documenting WoE bins. Flagship
examples (`05_derived_features.py`, plain pandas, **no NN at runtime**):

- `inst_decayed_delinq = Σ 1[late] × 0.89^(events ago)` — the dose-response
  curve translated literally (0.89⁶ ≈ ½: the measured half-life).
- `inst_mean_delay_last6` keeps its **sign** — paying early is information,
  per the archetype earliness gradient (a manual build would likely floor
  it at 0).
- `papp_max_same_day_apps`, `papp_n_reject_SCOFR` — the refusal-burst
  pattern from the probe extremes.
- `reg_debt_per_internal_month` — the debt-on-thin-file interaction.
- `hist_months_since_first_event` — tenure; became the **#1 derived
  feature by gain** in the final model (only the application-side external
  bureau scores and organization type rank above it).

Two kinds of evidence shaped the spec beyond the obvious: **directional
confirmation** — the probes' *signed* results establishing which way each
factor moves risk (tenure protective; earliness continuous; damage ≫
redemption) before features were committed, feeding documentation and any
future monotonicity constraints; and **licensed omissions** — near-zero
probe results acting as auditable permission to *skip* whole families
(DPD ladders, underpayment severities, trend batteries), each keeping one
cheap representative as a hedge since a null is conditional on this model
and book. Measured functional forms plus licensed omissions are why 52
features sufficed where a blind window×statistic sweep needs hundreds plus
a selection step.

**Full provenance: 52 features × three tests** ("—" = no contribution;
A = attribution, P = perturbation, E = embedding):

| Feature | From A | From P | From E |
|---|---|---|---|
| **Installments (17)** | | | |
| `inst_n_installments` | inst stream = 36% of signal | depth protective | archetypes differ in event counts |
| `inst_mean_delay_all` | delay = top-2 channel | cure-all = lifetime ceiling | earliness gradient → keep sign |
| `inst_max_delay_ever` | delay channel | cure-all (severity) | — |
| `inst_frac_late_all` | delay channel | cure-all | frac-late 0%→10% across archetypes |
| `inst_min_pay_ratio_ever` | payment_ratio top-3 | — | extremes show min-ratio 0.01–0.2 |
| `inst_n_severe_underpay` | ratio channel | mild-underpay ≈ 0 → threshold at *severe* | severe underpay in extremes |
| `inst_days_since_last_event` | recency mass at latest events | recency discounting | — |
| `inst_mean_delay_last6` | mass in last ~10 events | cure-last-6 step | signed earliness |
| `inst_frac_late_last6` | recency window | dose-response | profiles |
| `inst_n_late_last6` | recency window | dose-response | profiles |
| `inst_mean_pay_ratio_last6` | ratio channel, recent | — | ratio in profiles |
| `inst_mean_payment_last6_log` | amount_payment = #1 channel | — | — |
| `inst_mean_delay_last12` | recency window | cure-last-12 ≈ 80% | earliness |
| `inst_frac_late_last12` | recency window | dose-response | profiles |
| `inst_max_delay_last12` | recency window | dose-response | — |
| `inst_decayed_delinq` | forgetting-curve shape | half-life ≈ 6 → 0.89^k | — |
| `inst_recent_late_streak` | — | streak injection dominant (+14.8pp) | — |
| **Grid / POS (5)** | | | |
| `grid_future_installments_last` | #1 grid channel; snapshot reading | — | — |
| `grid_n_active_loans_last` | n_pos_loans / status-Active top | — | — |
| `grid_future_installments_mean12` | grid read in last ~12 months | — | — |
| `grid_n_active_loans_mean12` | same window | — | — |
| `pos_dpd_max_12m` | DPD channels low | zero-DPD ≈ 0 → licensed omission, one representative | DPD rare in all archetypes |
| **Card (5)** | | | |
| `card_util_last` | utilization top-4 grid; snapshot | — | high util in extremes |
| `card_balance_last_log` | balance/limit channels | — | — |
| `card_util_mean_12m` | util + 12m window | level > trend | util in probe stats |
| `card_dpd_max_12m` | DPD low | licensed omission, representative | — |
| `card_util_slope_12m` | — | flatten probe small → single trend feature | util slope in probe stats |
| **Bureau registry (10)** | | | |
| `reg_n_accounts` | reg stream 18% share | — | probe stat / profiles |
| `reg_n_active` | reg share | — | extremes: active accounts w/ debt |
| `reg_days_since_newest_account` | opening-recency = 47% of reg signal | — | credit appetite in extremes |
| `reg_mean_account_age_days` | channel bright across all 24 accounts | — | — |
| `reg_n_opened_last12m` | opening-recency dominance | — | burst credit-seeking |
| `reg_debt_total_log` | debt sum = #2 reg channel | — | extremes carry 2–3M debt |
| `reg_overdue_total_log` | overdue channels modest | clear-overdue −1.4pp | overdue in extremes |
| `reg_max_overdue_ever_log` | max-overdue channel | clear-overdue | — |
| `reg_n_bad_status_ever` | status counts low | status-clear ≈ 0 → simple counts only | — |
| `reg_n_bad_status_12m` | same | same + recency principle | — |
| **Prior applications (11)** | | | |
| `papp_n_apps` | 18% share; slow decay = whole résumé | — | n-apps in profiles |
| `papp_n_refused` | — (categoricals not IG'd) | sign flips by status | refusals mark riskiest archetype |
| `papp_refusal_rate` | — | status-dependence | refusal history in profiles |
| `papp_n_refused_last12m` | — | status-resolved recency | refusal bursts |
| `papp_days_since_last_refusal` | — | status-resolved recency | refusal bursts |
| `papp_n_reject_HC` | — | — | reject codes from extremes |
| `papp_n_reject_SCOFR` | — | — | reject codes from extremes |
| `papp_n_reject_LIMIT` | — | — | reject codes from extremes |
| `papp_max_same_day_apps` | — | — | same-day bursts in extremes |
| `papp_mean_term_count_payment` | count_payment = #1 papp channel | — | — |
| `papp_days_since_last_decision` | event-recency profile | drop-recent-app moves 31% | — |
| **Depth & thin file (4)** | | | |
| `hist_months_since_first_event` | — | tenure protective (+2.3pp) | 77 vs 35 months across archetypes |
| `has_no_internal_history` | missing-count channels attributed | — | thin-file island |
| `has_no_registry` | same | — | thin-file pattern |
| `reg_debt_per_internal_month` | debt channel | — | debt-on-thin-file interaction |

Read column-wise, each test has a fingerprint: **A** supplies *where*
(channels and windows — it touches nearly every row's choice of variable
and time range); **P** supplies *functional forms and licenses* (the decay
constant, streaks, tenure's direction, the omissions); **E** supplies
*concepts the others can't see* — notably the entire categorical block
(reject-reason codes, same-day bursts) and the interactions, exactly the
territory IG skipped and the probes didn't cover. Triangulated rows are
the high-confidence core; single-source rows (the E-only refusal block)
are where a validator should look first.

**The verdict** (`06_tabular_eval.py`, holdout scored once):

| Model | Holdout AUC |
|---|---|
| LightGBM, app features only (status quo) | 0.7517 |
| Full neural hybrid — the §5.4 rank-averaged ensemble (0.7816 on validation), scored once on holdout | 0.7765 |
| **LightGBM, app + 52 derived features** | **0.7771** |
| LightGBM, 52 derived features alone | 0.7046 |

**Gap closure = (0.7771 − 0.7517)/(0.7765 − 0.7517) = 102%.** Sanity
readings: derived-only (0.7046) ≈ the NN's behavior-only head (~0.707), so
the translation lost essentially nothing; and >100% is not magic — a GBM
on clean named features generalizes slightly better than the NN ensemble,
but it could never have *found* those features without the network saying
where to dig.

---

## 9. Process safeguards worth copying

- **Three-way split; holdout never drives decisions** — every tuning
  choice keyed on validation; holdout numbers produced once.
- **Scalers/vocabularies fitted on the training split only** — the
  time-series equivalent of not binning on the full sample.
- **Adversarial code review before long training runs** — independent
  reviewers tried to *refute* each other's findings; three confirmed root
  causes (§4.4) were fixed before they could poison weeks of results.
- **One-pass discipline** — features specified once from the findings,
  evaluated once. No peeking at feature performance and cherry-picking;
  that would quietly turn "discovery" into validation overfitting.

## 10. File-by-file map

| File | What it does | Key ideas inside |
|---|---|---|
| `src/01_build_streams.py` | raw tables → padded, scaled arrays + splits | channels, caps, masks, train-only scaling, the bug fixes |
| `src/02_baseline_lgbm.py` | app-only LightGBM | the status-quo row |
| `src/03_train_seq.py` | encoders + training loop | GRU/transformer, pooling, aux head, modality dropout, early stopping |
| `src/03b/03c_*.py` | LGBM fusion + final rank-average ensemble | stacking, `h`-as-columns, the 0.7816 gate |
| `src/04a_attribution.py` | Integrated Gradients | per-cell contributions vs the aux head |
| `src/04b_perturbation.py` | counterfactual edits | the stress-test catalog, dose-response |
| `src/04c_embedding.py` | clustering + direction probing | behavior space, archetypes, the unexplained 61% |
| `src/05_derived_features.py` | findings → 52 pandas features | provenance discipline |
| `src/06_tabular_eval.py` | final AUC table | gap closure, holdout-once |

## 11. Mini-glossary

**Epoch** one full pass over training data · **Loss** the error measure
training minimizes · **Gradient** per-weight (or per-input) sensitivity ·
**Backpropagation** the algorithm computing all gradients at once ·
**Dropout** random neuron-silencing against overfitting · **Embedding** a
learned fixed-length numeric summary (of a category, or a whole customer) ·
**GRU** recurrent encoder with a learned running state · **Transformer /
attention** encoder weighing all events against each other · **Pooling**
compressing a sequence of states into one vector · **Padding/mask** filler
for short sequences + the flag to ignore it · **Encoder** the sub-network
reading one stream into one vector · **Mixing layer** the small network
blending the four stream summaries (+ presence flags) into `h` · **Head**
the final small block turning a summary into the output probability ·
**MLP** multi-layer perceptron — a plain stack of §3.1-style layers ·
**Late fusion** merging a second data source only at the head · **Logit**
the score before squashing into a probability · **Stacking** one model's
outputs as another's input features · **Seed** the random-number starting
point; different seeds → usefully different trained models ·
**Rank-average ensemble** blend by averaging prediction ranks ·
**Integrated Gradients** attribution accumulating sensitivities along a
path from a neutral baseline; pieces sum to the score change ·
**Counterfactual** a what-if edit, re-scored · **k-means** groups nearby
points · **Archetype** a behavioral cluster found in embedding space ·
**Ridge** regression with a shrinkage penalty · **Self-supervised**
training without outcome labels by predicting held-out parts of the data ·
**Directional confirmation** a signed perturbation result fixing which way
a factor moves risk before a feature is built on it · **Licensed
omission** an auditable, probe-measured decision to skip a feature family
(conditional on this model/book; keep one representative as hedge).

---

## Appendix: how to read every figure

All attribution plots show one quantity, **mean |IG|** — average absolute
contribution over 10,000 validation cases against the behavior-only score.
Two rules: it is *magnitude, not direction* (signs live in the
perturbation chart), and influence requires variation (near-constant
channels can't attribute much; correlated channels split credit — read
`amount_payment`/`payment_ratio` as a block). Name decoding: `inst` =
installments, `grid` = monthly grid, `papp` = prior applications, `reg` =
bureau registry; `_num` = the stream's numeric channels (the categorical
halves aren't IG-attributable).

**`attr_inst/grid/papp_num/reg_num.png`** (two panels each): left bar chart
ranks channels by total |IG| ("how much does the model rely on this
lever"); right heatmap unrolls the same channels over time (brightness =
|IG|; color scale per-plot). Event streams align columns by *events before
application* (column 0 = each customer's most recent event); the grid uses
calendar months −96…0. Signatures: installments — bright mass in events
0–10; grid — black except the last ~12 months (current-portfolio
snapshot); prior apps — slow decay (each application weighty); registry —
opening-date channel bright across *all* 24 accounts (credit-acquisition
tempo). Caveat: column 0 pools customers whose latest event was last week
with those a year ago — the model knows (via the date channel); the
heatmap column doesn't show it.

**`attr_recency_inst.png`**: the installment heatmap collapsed across
channels — the model's *empirically learned forgetting curve* (peak at
events 0–1, halved by ~6–7, long tail), the direct justification for the
0.89 decay feature. "All" vs "top-risk decile" lines nearly coincide:
recency discounting is global, not special treatment of risky customers.

**`attr_recency_all_streams.png`**: the same profile for all four streams —
payments forget fast, applications and bureau accounts slowly, the grid
almost entirely within ~20 months. A different forgetting rate per data
source: what a uniform "last 12 months" window would flatten.

**`perturb_effects.png` / `perturb_effects_annotated.png`**: each bar = the
mean ΔPD (top-risk decile) for one edit applied to 8,000 cases, re-scored
through the full system. Right = raises risk, left = lowers (sanity-check
signs against intuition). Read families: the cure staircase
(dose-response), cure-all vs cure-all-but-last-12 (same pie split), the
two streak injections (damage half-life), the asymmetry (+14.8 vs −4.9pp).
Beware small means hiding dispersion: shuffle moves 27% of cases >1pp —
the "% moved" stat (annotated version, `perturb_summary.json`) is the
honest summary for structure probes. All effects within-model. Full
edit-by-edit dictionary:

| Edit | What is done | Question | Result (top-decile ΔPD, % moved) |
|---|---|---|---|
| `cure_last_1/3/6/12/all` | k most recent installments rewritten on-time & in-full | risk vs history depth (dose-response) | −0.2/−1.4/−2.8/−3.9/−4.9pp (2→19%) |
| `cure_all_but_last_12` | everything cured except 12 most recent | do old sins alone matter? | −0.7pp (7%) |
| `inject_streak_recent` | last 3 installments → 30d late, half-paid | cost of a fresh streak | **+14.8pp (89%)** |
| `inject_streak_18mo_ago` | same streak ~18 events earlier | decay of damage | +0.9pp (27%) |
| `drop_oldest_half` | older half of events deleted | tenure protective? | +2.3pp (37%) |
| `shuffle_event_order` | events reordered, values kept | does order matter? | ≈0 mean, 27% move |
| `underpay_10pct_all` | every payment ratio ×0.9 | chronic mild underpayment? | +0.4pp (3%) |
| `flatten_utilization_trend` | monthly utilization → its flat mean | level vs trend | −0.6pp (4%) |
| `zero_card_pos_dpd` | all statement DPD → 0 | statement DPD weight | −0.3pp (1%) |
| `clear_registry_bad_statuses` | bureau status-1–5 counts → 0 | bureau codes | −0.4pp (2%) |
| `clear_registry_overdue_amounts` | bureau overdue fields → 0 | bureau magnitudes | −1.4pp (7%) |
| `drop_most_recent_prior_app` | latest application deleted | latest episode | −1.0pp (31%; sign by status) |

**`embed_cluster_rates.png`**: a gains chart for the model's self-invented
segmentation — bar height = each archetype's *observed* default rate
(real outcomes), width ∝ size, red line = 8.1% base rate. The staircase
25.3% → 2.4% with the risk in a narrow pocket and the benign mass wide is
the proof the embedding carries real risk structure.

**`embed_umap.png`**: 8,000 customers as dots on a 2-D squash of the
384-dim behavior space. UMAP finds each customer's ~30 nearest neighbors
in the *full* space, then lays points on a sheet so neighbors stay
adjacent (a spring layout: neighbors attract, others repel). Golden rule:
**local neighborhoods are trustworthy; axes, orientation, long-range
distances, gaps are artifacts** (a rerun may come out rotated). Left panel
colors by archetype — contiguous territories confirm the clusters cut real
structure (clustering ran in the full space, so this is a cross-check, not
circular); borders touch, so behavior space is a continuum and archetypes
are cuts of it, like score bands. Right panel colors by the final score —
a smooth blue→red gradient (similar behavior ⇒ similar risk); the red zone
is the 25.3% archetype's territory. Subtlest reading: *positions* come
from behavior only, but *colors* include app features — so color variation
within a tight neighborhood is the app side deciding. Detached islands =
the thin-file population on the learned "empty-stream" vector. Use the map
qualitatively; quantitative claims belong to the bar chart and profile
table.

---

*Companion docs: `docs/POC_PLAN.md` (design) · `reports/findings.md`
(findings + provenance) · `reports/final_report.md` (results).*
