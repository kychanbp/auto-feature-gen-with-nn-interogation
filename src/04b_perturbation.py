"""Counterfactual perturbation probes on the frozen sequential model.

Apply controlled semantic edits to validation cases' behavioral arrays,
re-score, and report mean delta in predicted default probability. Edits are
defined in raw units and mapped through the stored scaling transforms.

Outputs: cache/perturb_summary.json, reports/figures/perturb_effects.png
"""
import json
import sys
from pathlib import Path

import lightgbm  # noqa: F401  (must load before torch: libomp clash on macOS)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from poclib import CACHE, EnsembleScorer, Streams, channel, fwd_slog

FIG = Path(__file__).resolve().parent.parent / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
N_SAMPLE = 8000

S = Streams()
scorer = EnsembleScorer(S)
va = np.where(S.split == 1)[0]
rng = np.random.RandomState(0)
sample = rng.choice(va, min(N_SAMPLE, len(va)), replace=False)

# channel indices
I_DELAY = channel(S, "inst", "delay_days")
I_RATIO = channel(S, "inst", "payment_ratio")
I_UNPAID = channel(S, "inst", "unpaid")
I_AMTPAY = channel(S, "inst", "amount_payment")
I_AMTINST = channel(S, "inst", "amount_installment")
G_UTIL = channel(S, "grid", "utilization")
G_DPD = [channel(S, "grid", c) for c in ("days_past_due", "pos_dpd")]
G_REGBAD = [channel(S, "grid", f"reg_status_{s}") for s in "12345"
            if f"reg_status_{s}" in S.meta["grid"]["channels"]]
R_OVER = [channel(S, "reg", c) for c in
          ("days_credit_overdue", "amount_credit_max_overdue",
           "amount_credit_sum_overdue")]
SC = S.meta["inst"]["scales"]
RATIO1 = fwd_slog(1.0, 1.0)          # payment_ratio = 1 in scaled space
LN = S.inst_len[sample].astype(int)


def scaled_delay(days):
    return fwd_slog(days, SC["delay_days"]["scale"])


def time_mask(length_arr, last_k=None, skip_last=None):
    """Boolean [n,120] mask selecting events by position from end."""
    m = np.zeros((len(length_arr), 120), bool)
    for i, ln in enumerate(length_arr):
        if ln == 0:
            continue
        lo, hi = 0, ln
        if last_k is not None:
            lo = max(0, ln - last_k)
        if skip_last is not None:
            hi = max(0, ln - skip_last)
        m[i, lo:hi] = True
    return m


def cure(inst, m):
    """Set selected events to perfectly-paid: delay<=0 kept, late->0,
    unpaid->paid in full, ratio<1 -> 1."""
    late = (inst[:, :, I_DELAY] > 0) & m
    inst[:, :, I_DELAY][late] = 0.0
    unpaid = (inst[:, :, I_UNPAID] > 0.5) & m
    inst[:, :, I_UNPAID][unpaid] = 0.0
    inst[:, :, I_DELAY][unpaid] = 0.0
    low = (inst[:, :, I_RATIO] < RATIO1) & m
    inst[:, :, I_RATIO][low] = RATIO1
    # paid-in-full: convert installment amount across the two channel scales
    fix = low | unpaid
    from poclib import inv_slog
    raw_inst = inv_slog(inst[:, :, I_AMTINST][fix],
                        SC["amount_installment"]["scale"])
    inst[:, :, I_AMTPAY][fix] = fwd_slog(raw_inst, SC["amount_payment"]["scale"])
    return inst


def base_arrays():
    return {
        "inst": S.inst[sample].astype("float32").copy(),
        "grid": S.grid[sample].astype("float32").copy(),
        "reg_num": S.reg_num[sample].astype("float32").copy(),
        "papp_num": S.papp_num[sample].astype("float32").copy(),
        "papp_cat": S.papp_cat[sample].copy(),
        "papp_len": S.papp_len[sample].copy(),
        "inst_len": S.inst_len[sample].copy(),
    }


def score(over):
    """Score sample through the full frozen ensemble with array overrides."""
    return scorer.score(sample, overrides=over or None)


p0 = score({})
print(f"baseline mean p = {p0.mean():.4f} on {len(sample)} val cases", flush=True)

EDITS = {}

# --- delinquency cures ---
for k in (1, 3, 6, 12):
    a = base_arrays()
    EDITS[f"cure_last_{k}_installments"] = {
        "inst": cure(a["inst"], time_mask(LN, last_k=k))}
a = base_arrays()
EDITS["cure_all_installments"] = {"inst": cure(a["inst"], time_mask(LN))}
a = base_arrays()
EDITS["cure_all_but_last_12"] = {
    "inst": cure(a["inst"], time_mask(LN, skip_last=12))}

# --- structure probes ---
a = base_arrays()
inst = a["inst"]
for i, ln in enumerate(LN):
    if ln > 1:
        perm = rng.permutation(ln)
        inst[i, :ln] = inst[i, perm]
EDITS["shuffle_event_order"] = {"inst": inst}

a = base_arrays()
inst2 = np.zeros_like(a["inst"])
newlen = a["inst_len"].copy()
for i, ln in enumerate(LN):
    if ln > 1:
        keep = ln - ln // 2
        inst2[i, :keep] = a["inst"][i, ln - keep:ln]
        newlen[i] = keep
EDITS["drop_oldest_half"] = {"inst": inst2, "inst_len": newlen}

# --- payment behavior ---
a = base_arrays()
r = a["inst"][:, :, I_RATIO]
ev = time_mask(LN)
raw_ratio = np.expm1(np.abs(r)) * np.sign(r)
new_ratio = np.clip(raw_ratio * 0.9, 0, 3)
a["inst"][:, :, I_RATIO][ev] = fwd_slog(new_ratio, 1.0)[ev]
EDITS["underpay_10pct_all"] = {"inst": a["inst"]}

# --- synthetic delinquency streaks (dose at two recencies) ---
for name, offset in (("inject_streak_recent", 0), ("inject_streak_18mo_ago", 18)):
    a = base_arrays()
    inst = a["inst"]
    d30 = scaled_delay(30.0)
    for i, ln in enumerate(LN):
        hi = ln - offset
        lo = hi - 3
        if lo < 0:
            continue
        inst[i, lo:hi, I_DELAY] = d30
        inst[i, lo:hi, I_RATIO] = fwd_slog(0.5, 1.0)
    EDITS[name] = {"inst": inst}

# --- monthly grid probes ---
a = base_arrays()
g = a["grid"]
util = g[:, :, G_UTIL]
act = util > 0
mean_util = np.where(act.sum(1, keepdims=True) > 0,
                     util.sum(1, keepdims=True) /
                     np.maximum(act.sum(1, keepdims=True), 1), 0)
g[:, :, G_UTIL] = np.where(act, np.broadcast_to(mean_util, util.shape), util)
EDITS["flatten_utilization_trend"] = {"grid": g}

a = base_arrays()
for j in G_DPD:
    a["grid"][:, :, j] = 0.0
EDITS["zero_card_pos_dpd"] = {"grid": a["grid"]}

a = base_arrays()
for j in G_REGBAD:
    a["grid"][:, :, j] = 0.0
EDITS["clear_registry_bad_statuses"] = {"grid": a["grid"]}

# --- registry account stream ---
a = base_arrays()
for j in R_OVER:
    a["reg_num"][:, :, j] = 0.0
EDITS["clear_registry_overdue_amounts"] = {"reg_num": a["reg_num"]}

# --- drop most recent prior application ---
a = base_arrays()
pl = a["papp_len"].astype(int)
pn, pc = a["papp_num"], a["papp_cat"]
for i, ln in enumerate(pl):
    if ln > 0:
        pn[i, ln - 1] = 0
        pc[i, ln - 1] = 0
EDITS["drop_most_recent_prior_app"] = {
    "papp_num": pn, "papp_cat": pc,
    "papp_len": np.maximum(a["papp_len"] - 1, 0).astype(a["papp_len"].dtype)}

results = {}
hi_mask = p0 >= np.quantile(p0, 0.9)
for name, over in EDITS.items():
    p1 = score(over)
    d = p1 - p0
    results[name] = {
        "mean_delta": float(d.mean()),
        "mean_delta_top_decile": float(d[hi_mask].mean()),
        "frac_moved_1pp": float((np.abs(d) > 0.01).mean()),
        "mean_abs_delta": float(np.abs(d).mean()),
    }
    print(f"{name:35s} dP {d.mean():+.4f} (top decile {d[hi_mask].mean():+.4f}, "
          f"|dP|>1pp: {(np.abs(d) > 0.01).mean():.1%})", flush=True)

(CACHE / "perturb_summary.json").write_text(json.dumps(
    {"model": "final_ensemble", "n_sample": len(sample),
     "baseline_mean_p": float(p0.mean()), "edits": results}))

names = list(results)
vals = [results[n]["mean_delta_top_decile"] for n in names]
fig, ax = plt.subplots(figsize=(9, 6))
order = np.argsort(vals)
ax.barh([names[i] for i in order], [vals[i] for i in order])
ax.set_xlabel("mean delta P(default), top risk decile")
ax.set_title("Counterfactual probes (frozen model)")
fig.tight_layout()
fig.savefig(FIG / "perturb_effects.png", dpi=120)
print("DONE 04b", flush=True)
