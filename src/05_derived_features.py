"""Implement the curated feature spec from reports/findings.md as plain
pandas aggregations over the raw tables. Output: cache/derived_features.parquet
(one row per train case_id). Provenance for every feature is documented in
findings.md §4.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "agent-race-data"
CACHE = Path.home() / ".cache" / "monee_seq_poc"

idx = pd.read_parquet(CACHE / "case_index.parquet")
cases = idx[["case_id"]].copy()
print(f"{len(cases)} cases", flush=True)
F = cases.set_index("case_id")

# ------------------------------------------------ installments
ip = pd.read_parquet(DATA / "historical_installment_payments.parquet")
ip = ip[ip.case_id.isin(F.index)]
ip = ip.sort_values(["case_id", "days_installment"], kind="mergesort")
ip["delay"] = ip.days_entry_payment - ip.days_installment
ip["late"] = (ip.delay > 0).astype(float)
ratio = np.where(ip.amount_installment > 0,
                 ip.amount_payment / ip.amount_installment, 1.0)
ip["ratio"] = np.nan_to_num(ratio, nan=0.0).clip(0, 3)

g = ip.groupby("case_id")
F["inst_n_installments"] = g.size()
F["inst_mean_delay_all"] = g.delay.mean()
F["inst_max_delay_ever"] = g.delay.max()
F["inst_frac_late_all"] = g.late.mean()
F["inst_min_pay_ratio_ever"] = g.ratio.min()
F["inst_n_severe_underpay"] = g.ratio.apply(lambda s: float((s < 0.5).sum()))
F["inst_days_since_last_event"] = -g.days_installment.max()

# last-k windows via per-case tail ranks (vectorized)
pos_from_end = g.cumcount(ascending=False)
for k in (6, 12):
    w = ip[pos_from_end < k].groupby("case_id")
    F[f"inst_mean_delay_last{k}"] = w.delay.mean()
    F[f"inst_frac_late_last{k}"] = w.late.mean()
    if k == 12:
        F["inst_max_delay_last12"] = w.delay.max()
    if k == 6:
        F["inst_n_late_last6"] = w.late.sum()
        F["inst_mean_pay_ratio_last6"] = w.ratio.mean()
        F["inst_mean_payment_last6_log"] = np.log1p(w.amount_payment.mean())

# exponentially decayed delinquency (half-life ~6 events) + end streak
ip["decay_w"] = 0.89 ** pos_from_end
F["inst_decayed_delinq"] = (ip.late * ip.decay_w).groupby(ip.case_id).sum()


def end_streak(late_vals):
    s = 0
    for v in late_vals[::-1]:
        if v > 0:
            s += 1
        else:
            break
    return float(s)


F["inst_recent_late_streak"] = g.late.apply(lambda s: end_streak(s.to_numpy()))
del ip

# ------------------------------------------------ monthly grid burden
pos = pd.read_parquet(DATA / "historical_pos_cash_monthly.parquet")
pos = pos[pos.case_id.isin(F.index)]
last = pos[pos.months_relative == pos.groupby("case_id").months_relative
           .transform("max")].groupby("case_id")
F["grid_future_installments_last"] = last.count_installment_future.sum()
F["grid_n_active_loans_last"] = last.apply(
    lambda d: float((d.category_contract_status == "Active").sum()),
    include_groups=False)
m12 = pos[pos.months_relative >= -12]
F["grid_future_installments_mean12"] = (
    m12.groupby(["case_id", "months_relative"]).count_installment_future
    .sum().groupby("case_id").mean())
F["grid_n_active_loans_mean12"] = (
    m12[m12.category_contract_status == "Active"]
    .groupby(["case_id", "months_relative"]).size().groupby("case_id").mean())
F["pos_dpd_max_12m"] = m12.groupby("case_id").days_past_due.max()
first_pos = pos.groupby("case_id").months_relative.min()
del pos, m12

cc = pd.read_parquet(DATA / "historical_card_monthly.parquet")
cc = cc[cc.case_id.isin(F.index)]
cm = cc.groupby(["case_id", "months_relative"]).agg(
    bal=("amount_balance", "sum"), lim=("amount_credit_limit_actual", "sum"),
    dpd=("days_past_due", "max")).reset_index()
cm["util"] = np.where(cm.lim > 0, cm.bal / cm.lim, 0.0).clip(0, 2)
gl = cm[cm.months_relative == cm.groupby("case_id").months_relative
        .transform("max")].groupby("case_id")
F["card_util_last"] = gl.util.first()
F["card_balance_last_log"] = np.log1p(gl.bal.first().clip(lower=0))
c12 = cm[cm.months_relative >= -12]
F["card_util_mean_12m"] = c12.groupby("case_id").util.mean()
F["card_dpd_max_12m"] = c12.groupby("case_id").dpd.max()


def slope(d):
    if len(d) < 6:
        return 0.0
    return float(np.polyfit(d.months_relative, d.util, 1)[0] * 12)


F["card_util_slope_12m"] = c12.groupby("case_id")[["months_relative", "util"]]\
    .apply(slope, include_groups=False)
first_card = cc.groupby("case_id").months_relative.min()
del cc, cm, c12

# ------------------------------------------------ external registry
br = pd.read_parquet(DATA / "external_credit_registry.parquet")
br = br[br.case_id.isin(F.index)]
gb = br.groupby("case_id")
F["reg_n_accounts"] = gb.size()
F["reg_n_active"] = gb.account_status.apply(
    lambda s: float((s == "Active").sum()))
F["reg_days_since_newest_account"] = -gb.days_since_credit_opened.max()
F["reg_mean_account_age_days"] = -gb.days_since_credit_opened.mean()
F["reg_n_opened_last12m"] = gb.days_since_credit_opened.apply(
    lambda s: float((s > -365).sum()))
F["reg_debt_total_log"] = np.log1p(gb.amount_credit_sum_debt.sum().clip(lower=0))
F["reg_overdue_total_log"] = np.log1p(
    gb.amount_credit_sum_overdue.sum().clip(lower=0))
F["reg_max_overdue_ever_log"] = np.log1p(
    gb.amount_credit_max_overdue.max().clip(lower=0))

bb = pd.read_parquet(DATA / "external_credit_registry_monthly.parquet")
bb = bb.merge(br[["case_id", "external_record_id"]], on="external_record_id")
bad = bb[bb.status.isin(list("12345"))]
F["reg_n_bad_status_ever"] = bad.groupby("case_id").size()
F["reg_n_bad_status_12m"] = bad[bad.months_relative >= -12]\
    .groupby("case_id").size()
del bb, bad, br

# ------------------------------------------------ prior applications
pa = pd.read_parquet(DATA / "historical_applications.parquet")
pa = pa[pa.case_id.isin(F.index)]
gp = pa.groupby("case_id")
F["papp_n_apps"] = gp.size()
ref = pa[pa.category_contract_status == "Refused"]
F["papp_n_refused"] = ref.groupby("case_id").size()
F["papp_refusal_rate"] = (F.papp_n_refused / F.papp_n_apps)
F["papp_n_refused_last12m"] = ref[ref.days_decision > -365]\
    .groupby("case_id").size()
F["papp_days_since_last_refusal"] = -ref.groupby("case_id").days_decision.max()
for code in ("HC", "SCOFR", "LIMIT"):
    F[f"papp_n_reject_{code}"] = ref[ref.code_reject_reason == code]\
        .groupby("case_id").size()
F["papp_max_same_day_apps"] = (
    pa.groupby(["case_id", "days_decision"]).size().groupby("case_id").max())
F["papp_mean_term_count_payment"] = gp.count_payment.mean()
F["papp_days_since_last_decision"] = -gp.days_decision.max()
first_papp = gp.days_decision.min() / 30.44
del pa, ref

# ------------------------------------------------ depth & flags
first_inst = F.inst_days_since_last_event * np.nan  # placeholder dtype
ip_first = pd.read_parquet(
    DATA / "historical_installment_payments.parquet",
    columns=["case_id", "days_installment"])
ip_first = ip_first[ip_first.case_id.isin(F.index)]
first_inst = ip_first.groupby("case_id").days_installment.min() / 30.44
del ip_first
depth = pd.concat([first_inst, first_papp, first_pos, first_card], axis=1)
F["hist_months_since_first_event"] = -depth.min(axis=1)
F["has_no_internal_history"] = F.inst_n_installments.isna().astype(float)
F["has_no_registry"] = F.reg_n_accounts.isna().astype(float)
F["reg_debt_per_internal_month"] = (
    np.expm1(F.reg_debt_total_log.fillna(0))
    / (1 + F.hist_months_since_first_event.fillna(0))).pipe(np.log1p)

out = F.reset_index()
count_cols = [c for c in out.columns if c.startswith(("papp_n_", "reg_n_",
              "inst_n_", "papp_max", "grid_"))]
out[count_cols] = out[count_cols].fillna(0)
print(f"{out.shape[1] - 1} features, NaN share: "
      f"{out.drop(columns='case_id').isna().mean().mean():.3f}", flush=True)
out.to_parquet(CACHE / "derived_features.parquet")
print("DONE 05", flush=True)
