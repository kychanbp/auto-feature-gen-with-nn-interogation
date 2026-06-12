"""Build per-case sequence arrays for the sequential default model.

Outputs (to ~/.cache/monee_seq_poc/):
  case_index.parquet            case_id, target, split (0=train,1=val,2=holdout)
  inst.f16.npy   [N,120,Ci]     installment event stream (left-aligned, scaled)
  inst_len.npy
  papp_num.f16.npy [N,20,Cp]    prior-application events, numeric channels
  papp_cat.i16.npy [N,20,Kp]    prior-application events, categorical codes
  papp_len.npy
  reg_num.f16.npy  [N,24,Cr]    registry-account events, numeric channels
  reg_cat.i16.npy  [N,24,Kr]    registry-account events, categorical codes
  reg_len.npy
  grid.f16.npy    [N,97,Cg]     calendar monthly grid, months -96..0
  app_num.f16.npy [N,Ca]        current-application numerics (late fusion only)
  app_cat.i16.npy [N,Ka]
  meta.json                     channel names, vocabs, scales, config

Constraints honored: no hand-crafted temporal aggregates (only unit-fixes:
delay, payment_ratio, utilization); scalers/vocabs fit on TRAIN split only;
categorical PAD=0, UNK=1.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
DATA = Path(__file__).resolve().parent.parent / "agent-race-data"
CACHE = Path.home() / ".cache" / "monee_seq_poc"
CACHE.mkdir(parents=True, exist_ok=True)

L_INST, L_PAPP, L_REG = 120, 20, 24
N_MONTHS = 97  # months_relative -96..0 -> index m+96
SENTINEL = 365243.0

META = {"config": {"L_INST": L_INST, "L_PAPP": L_PAPP, "L_REG": L_REG,
                   "N_MONTHS": N_MONTHS, "seed": SEED}}


def log(msg):
    print(msg, flush=True)


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def robust_q(v):
    """q99 of |v| with a non-degenerate fallback: if q99 is 0 (channel zero in
    >99% of rows), use the max |v| of the nonzero values so magnitudes survive
    instead of saturating to +-5."""
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return 1.0
    q = float(np.quantile(np.abs(v), 0.99))
    if q <= 0:
        nz = np.abs(v[v != 0])
        q = float(nz.max()) if len(nz) else 1.0
    return max(q, 1e-6)


def fit_scales(df, cols, train_mask, days_cols=()):
    """Per-channel scale on train rows. days_* cols: q99 of |x/365| (keeps
    calendar interpretation, never clips real ages/horizons); others: q99 of
    |signed_log1p(x)|."""
    scales = {}
    for c in cols:
        x = df.loc[train_mask, c].to_numpy(dtype="float64")
        if c in days_cols:
            scales[c] = {"kind": "days", "scale": robust_q(x / 365.0)}
        else:
            scales[c] = {"kind": "slog", "scale": robust_q(signed_log1p(x))}
    return scales


def apply_scales(df, cols, scales):
    out = np.empty((len(df), len(cols)), dtype="float32")
    for j, c in enumerate(cols):
        x = df[c].to_numpy(dtype="float64")
        s = scales[c]
        if s["kind"] == "days":
            v = x / 365.0 / s["scale"]
        else:
            v = signed_log1p(x) / s["scale"]
        out[:, j] = np.clip(np.nan_to_num(v, nan=0.0), -5, 5)
    return out


def fit_vocab(series, train_mask):
    cats = series[train_mask].dropna().astype(str).value_counts().index.tolist()
    return {c: i + 2 for i, c in enumerate(cats)}  # 0=PAD, 1=UNK/missing


def apply_vocab(series, vocab):
    return series.astype(str).map(vocab).fillna(1).astype("int16").to_numpy()


def left_align_slots(case_codes, n_cases, max_len):
    """For rows sorted by (case_code, time): keep the LAST max_len rows per
    case, return (keep_mask, slot index 0..len-1, lengths per case)."""
    sizes = np.bincount(case_codes, minlength=n_cases)
    starts = np.zeros(n_cases, dtype=np.int64)
    starts[1:] = np.cumsum(sizes)[:-1]
    pos = np.arange(len(case_codes)) - starts[case_codes]
    drop = np.maximum(sizes - max_len, 0)
    slot = pos - drop[case_codes]
    keep = slot >= 0
    lengths = np.minimum(sizes, max_len).astype("int16")
    return keep, slot, lengths


def build_index():
    log("== case index & splits ==")
    tr = pd.read_parquet(DATA / "train.parquet", columns=["case_id", "target_event_flag"])
    tr = tr.sort_values("case_id").reset_index(drop=True)
    rng = np.random.RandomState(SEED)
    y = tr.target_event_flag.to_numpy()
    split = np.zeros(len(tr), dtype="int8")
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n = len(idx)
        split[idx[int(0.70 * n):int(0.85 * n)]] = 1
        split[idx[int(0.85 * n):]] = 2
    tr["split"] = split
    tr.to_parquet(CACHE / "case_index.parquet")
    log(f"N={len(tr)} train/val/holdout = "
        f"{(split == 0).sum()}/{(split == 1).sum()}/{(split == 2).sum()}; "
        f"target rate per split = "
        f"{[round(y[split == s].mean(), 4) for s in (0, 1, 2)]}")
    case_pos = pd.Series(np.arange(len(tr)), index=tr.case_id)
    train_cases = set(tr.case_id[split == 0])
    return tr, case_pos, train_cases


def build_installments(case_pos, train_cases, n_cases):
    log("== installments stream ==")
    ip = pd.read_parquet(DATA / "historical_installment_payments.parquet")
    ip = ip[ip.case_id.isin(case_pos.index)].copy()
    ip = ip.sort_values(["case_id", "days_installment", "prior_case_id",
                         "number_installment_number"], kind="mergesort")
    ip["unpaid"] = ip.days_entry_payment.isna().astype("float64")
    ip["delay_days"] = (ip.days_entry_payment - ip.days_installment)
    ratio = np.where(ip.amount_installment > 0,
                     ip.amount_payment / ip.amount_installment, 1.0)
    ip["payment_ratio"] = np.clip(np.nan_to_num(ratio, nan=0.0), 0, 3)
    ip["new_loan"] = (ip.prior_case_id != ip.groupby("case_id").prior_case_id
                      .shift()).astype("float64")
    num_cols = ["days_installment", "delay_days", "amount_installment",
                "amount_payment", "payment_ratio", "number_installment_number",
                "number_installment_version", "unpaid", "new_loan"]
    days_cols = {"days_installment"}
    tmask = ip.case_id.isin(train_cases).to_numpy()
    scales = fit_scales(ip, num_cols, tmask, days_cols)
    # keep canonical unit-fixes lightly scaled, flags raw
    scales["payment_ratio"] = {"kind": "slog", "scale": 1.0}
    scales["unpaid"] = {"kind": "slog", "scale": 1.0}
    scales["new_loan"] = {"kind": "slog", "scale": 1.0}
    vals = apply_scales(ip, num_cols, scales)
    codes = case_pos[ip.case_id].to_numpy()
    keep, slot, lengths = left_align_slots(codes, n_cases, L_INST)
    arr = np.zeros((n_cases, L_INST, len(num_cols)), dtype="float16")
    arr[codes[keep], slot[keep]] = vals[keep].astype("float16")
    np.save(CACHE / "inst.f16.npy", arr)
    np.save(CACHE / "inst_len.npy", lengths)
    META["inst"] = {"num_cols": num_cols, "scales": scales}
    log(f"inst array {arr.shape}, cases with events: {(lengths > 0).sum()}")
    del ip, arr


def build_event_stream(name, df, case_pos, train_cases, n_cases, max_len,
                       sort_col, num_cols, cat_cols, days_cols,
                       extra_sort=None):
    log(f"== {name} stream ==")
    df = df[df.case_id.isin(case_pos.index)].copy()
    # sentinel -> NaN
    for c in num_cols:
        x = df[c]
        df[c] = x.mask(x == SENTINEL)
    df["n_missing"] = df[num_cols].isna().sum(axis=1).astype("float64")
    sort_keys = ["case_id", sort_col] + (extra_sort or [])
    df = df.sort_values(sort_keys, kind="mergesort")
    tmask = df.case_id.isin(train_cases).to_numpy()
    all_num = num_cols + ["n_missing"]
    scales = fit_scales(df, all_num, tmask, days_cols)
    vals = apply_scales(df, all_num, scales)
    vocabs = {c: fit_vocab(df[c], tmask) for c in cat_cols}
    cats = np.stack([apply_vocab(df[c], vocabs[c]) for c in cat_cols], axis=1)
    codes = case_pos[df.case_id].to_numpy()
    keep, slot, lengths = left_align_slots(codes, n_cases, max_len)
    num_arr = np.zeros((n_cases, max_len, len(all_num)), dtype="float16")
    cat_arr = np.zeros((n_cases, max_len, len(cat_cols)), dtype="int16")
    num_arr[codes[keep], slot[keep]] = vals[keep].astype("float16")
    cat_arr[codes[keep], slot[keep]] = cats[keep]
    np.save(CACHE / f"{name}_num.f16.npy", num_arr)
    np.save(CACHE / f"{name}_cat.i16.npy", cat_arr)
    np.save(CACHE / f"{name}_len.npy", lengths)
    META[name] = {"num_cols": all_num, "cat_cols": cat_cols, "scales": scales,
                  "vocabs": vocabs}
    log(f"{name} arrays {num_arr.shape}/{cat_arr.shape}, "
        f"cases with events: {(lengths > 0).sum()}")


def is_cat(series):
    return not pd.api.types.is_numeric_dtype(series)


def build_prior_apps(case_pos, train_cases, n_cases):
    pa = pd.read_parquet(DATA / "historical_applications.parquet")
    cat_cols = [c for c in pa.columns if is_cat(pa[c])]
    num_cols = [c for c in pa.columns
                if c not in cat_cols + ["case_id", "prior_case_id"]]
    days_cols = {c for c in num_cols if c.startswith("days_")} | {"hour_application_start"}
    days_cols.discard("hour_application_start")
    build_event_stream("papp", pa, case_pos, train_cases, n_cases, L_PAPP,
                       "days_decision", num_cols, cat_cols,
                       {c for c in num_cols if c.startswith("days_")},
                       extra_sort=["prior_case_id"])


def build_registry(case_pos, train_cases, n_cases):
    br = pd.read_parquet(DATA / "external_credit_registry.parquet")
    cat_cols = ["account_status", "currency_code", "account_type"]
    num_cols = [c for c in br.columns
                if c not in cat_cols + ["case_id", "external_record_id"]]
    build_event_stream("reg", br, case_pos, train_cases, n_cases, L_REG,
                       "days_since_credit_opened", num_cols, cat_cols,
                       {c for c in num_cols if c.startswith("days_")},
                       extra_sort=["external_record_id"])


def build_grid(case_pos, train_cases, n_cases):
    log("== monthly grid ==")
    channels = []
    grid = None

    def add_block(frame, value_cols, codes, midx):
        nonlocal grid
        block = np.zeros((n_cases, N_MONTHS, len(value_cols)), dtype="float32")
        block[codes, midx] = frame[value_cols].to_numpy(dtype="float32")
        grid = block if grid is None else np.concatenate([grid, block], axis=2)
        channels.extend(value_cols)

    # ---- card monthly ----
    cc = pd.read_parquet(DATA / "historical_card_monthly.parquet")
    cc = cc[cc.case_id.isin(case_pos.index)]
    num = [c for c in cc.columns if c not in
           ("prior_case_id", "case_id", "months_relative", "category_contract_status",
            "days_past_due", "days_past_due_tolerance")]
    g = cc.groupby(["case_id", "months_relative"])
    agg = g[num].sum(min_count=1)
    agg[["days_past_due", "days_past_due_tolerance"]] = \
        g[["days_past_due", "days_past_due_tolerance"]].max()
    agg["n_card_loans"] = g.size()
    st = cc.assign(s=cc.category_contract_status.where(
        cc.category_contract_status.isin(["Active", "Completed"]), "Other"))
    stc = st.groupby(["case_id", "months_relative", "s"]).size().unstack(fill_value=0)
    agg = agg.join(stc.add_prefix("card_status_")).fillna(0).reset_index()
    lim = agg.amount_credit_limit_actual.to_numpy()
    agg["utilization"] = np.clip(
        np.where(lim > 0, agg.amount_balance / lim, 0), 0, 2)
    codes = case_pos[agg.case_id].to_numpy()
    midx = (agg.months_relative + 96).to_numpy()
    card_cols = [c for c in agg.columns if c not in ("case_id", "months_relative")]
    add_block(agg, card_cols, codes, midx)
    del cc, agg, st, stc

    # ---- pos monthly ----
    pos = pd.read_parquet(DATA / "historical_pos_cash_monthly.parquet")
    pos = pos[pos.case_id.isin(case_pos.index)]
    g = pos.groupby(["case_id", "months_relative"])
    agg = g[["count_installment", "count_installment_future"]].sum(min_count=1)
    agg[["pos_dpd", "pos_dpd_tol"]] = g[["days_past_due", "days_past_due_tolerance"]].max()
    agg["n_pos_loans"] = g.size()
    st = pos.assign(s=pos.category_contract_status.where(
        pos.category_contract_status.isin(["Active", "Completed", "Signed"]), "Other"))
    stc = st.groupby(["case_id", "months_relative", "s"]).size().unstack(fill_value=0)
    agg = agg.join(stc.add_prefix("pos_status_")).fillna(0).reset_index()
    codes = case_pos[agg.case_id].to_numpy()
    midx = (agg.months_relative + 96).to_numpy()
    pos_cols = [c for c in agg.columns if c not in ("case_id", "months_relative")]
    add_block(agg, pos_cols, codes, midx)
    del pos, agg, st, stc

    # ---- registry monthly: counts per status code per case-month ----
    br = pd.read_parquet(DATA / "external_credit_registry.parquet",
                         columns=["case_id", "external_record_id"])
    bb = pd.read_parquet(DATA / "external_credit_registry_monthly.parquet")
    bb = bb.merge(br, on="external_record_id", how="inner")
    bb = bb[bb.case_id.isin(case_pos.index)]
    stc = (bb.groupby(["case_id", "months_relative", "status"]).size()
           .unstack(fill_value=0).reset_index())
    status_cols = [c for c in stc.columns if c not in ("case_id", "months_relative")]
    stc = stc.rename(columns={c: f"reg_status_{c}" for c in status_cols})
    status_cols = [f"reg_status_{c}" for c in status_cols]
    codes = case_pos[stc.case_id].to_numpy()
    midx = (stc.months_relative + 96).to_numpy()
    add_block(stc, status_cols, codes, midx)
    del bb, br, stc

    # ---- scale: q99 of slog over each channel's own NONZERO cells of TRAIN
    # cases (pooling across streams' active months deflates scales and
    # saturates sparse channels) ----
    tr_rows = np.array([case_pos[c] for c in sorted(train_cases)])
    scales = {}
    for j, c in enumerate(channels):
        if c == "utilization":
            scales[c] = {"kind": "raw"}
            continue
        col = grid[tr_rows][:, :, j]
        v = signed_log1p(col[col != 0])
        q = robust_q(v) if v.size else 1.0
        scales[c] = {"kind": "slog", "scale": q}
        grid[:, :, j] = np.clip(signed_log1p(grid[:, :, j]) / q, -5, 5)
    np.save(CACHE / "grid.f16.npy", grid.astype("float16"))
    META["grid"] = {"channels": channels, "scales": scales}
    log(f"grid array {grid.shape}; channels={len(channels)}")
    del grid


def build_app(case_pos, train_cases, tr_index):
    log("== current-application features (late fusion) ==")
    app = pd.read_parquet(DATA / "train.parquet")
    app = app.set_index("case_id").loc[tr_index.case_id].reset_index()
    cat_cols = [c for c in app.columns
                if is_cat(app[c]) and c != "case_id"]
    num_cols = [c for c in app.columns
                if c not in cat_cols + ["case_id", "target_event_flag"]]
    for c in num_cols:
        x = app[c]
        app[c] = x.mask(x == SENTINEL)
    miss_cols = [c for c in num_cols if app[c].isna().mean() > 0.05]
    for c in miss_cols:
        app[f"miss_{c}"] = app[c].isna().astype("float64")
    all_num = num_cols + [f"miss_{c}" for c in miss_cols]
    tmask = app.case_id.isin(train_cases).to_numpy()
    scales = fit_scales(app, all_num, tmask,
                        {c for c in num_cols if c.startswith("days_")})
    vals = apply_scales(app, all_num, scales)
    vocabs = {c: fit_vocab(app[c], tmask) for c in cat_cols}
    cats = np.stack([apply_vocab(app[c], vocabs[c]) for c in cat_cols], axis=1)
    np.save(CACHE / "app_num.f16.npy", vals.astype("float16"))
    np.save(CACHE / "app_cat.i16.npy", cats)
    META["app"] = {"num_cols": all_num, "cat_cols": cat_cols, "scales": scales,
                   "vocabs": vocabs}
    log(f"app arrays {vals.shape}/{cats.shape}")


def verify(tr_index):
    """Independent re-computation for 3 cases with history."""
    log("== verify ==")
    lengths = np.load(CACHE / "inst_len.npy")
    arr = np.load(CACHE / "inst.f16.npy", mmap_mode="r")
    meta = json.loads((CACHE / "meta.json").read_text())
    rows = np.where((lengths > 5) & (lengths < L_INST))[0][:3]
    ip = pd.read_parquet(DATA / "historical_installment_payments.parquet")
    for r in rows:
        cid = int(tr_index.case_id.iloc[r])
        sub = ip[ip.case_id == cid].sort_values(
            ["days_installment", "prior_case_id", "number_installment_number"],
            kind="mergesort")
        assert lengths[r] == len(sub), (cid, lengths[r], len(sub))
        last = sub.iloc[-1]
        delay = (last.days_entry_payment - last.days_installment)
        sc = meta["inst"]["scales"]["delay_days"]["scale"]
        expect = np.clip(np.sign(delay) * np.log1p(abs(delay)) / sc, -5, 5)
        got = float(arr[r, lengths[r] - 1, 1])
        assert abs(got - expect) < 0.02, (cid, got, expect)
        log(f"case {cid}: len {lengths[r]} ok, last delay {delay:.0f}d "
            f"scaled {got:.3f} == {expect:.3f}")
    log("verify OK")


def main():
    force = "--force" in sys.argv
    # resume support: merge prior meta, skip stages whose outputs exist
    meta_path = CACHE / "meta.json"
    if meta_path.exists() and not force:
        META.update(json.loads(meta_path.read_text()))

    def done(*files):
        return not force and all((CACHE / f).exists() for f in files)

    if done("case_index.parquet"):
        tr_index = pd.read_parquet(CACHE / "case_index.parquet")
        case_pos = pd.Series(np.arange(len(tr_index)), index=tr_index.case_id)
        train_cases = set(tr_index.case_id[tr_index.split == 0])
        log("case index: cached")
    else:
        tr_index, case_pos, train_cases = build_index()
    n = len(tr_index)
    if done("inst.f16.npy", "inst_len.npy") and "inst" in META:
        log("installments: cached")
    else:
        build_installments(case_pos, train_cases, n)
    if done("papp_num.f16.npy") and "papp" in META:
        log("papp: cached")
    else:
        build_prior_apps(case_pos, train_cases, n)
    if done("reg_num.f16.npy") and "reg" in META:
        log("reg: cached")
    else:
        build_registry(case_pos, train_cases, n)
    if done("grid.f16.npy") and "grid" in META:
        log("grid: cached")
    else:
        build_grid(case_pos, train_cases, n)
    if done("app_num.f16.npy") and "app" in META:
        log("app: cached")
    else:
        build_app(case_pos, train_cases, tr_index)
    meta_path.write_text(json.dumps(META))
    verify(tr_index)
    log("ALL DONE")


if __name__ == "__main__":
    main()
