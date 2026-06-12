"""Embedding analysis: behavioral archetypes + predictive-direction probing.

1. Compute behavioral embedding h for all validation cases.
2. k-means clustering -> archetype table (size, default rate, behavioral
   profile from raw-unit statistics).
3. Predictive direction: ridge fit h -> model logit; probe this direction
   (and top PCA components of h) against an interpretable stat dictionary;
   low-R2 directions flagged with extreme cases for manual inspection.

Outputs: cache/embed_summary.json, reports/figures/embed_*.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from poclib import CACHE, Streams, channel, inv_slog, to_raw

FIG = Path(__file__).resolve().parent.parent / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
# behavioral embedding of the gated ensemble = concat of its h sources
H_TAGS = ("g2", "g3", "g5")

S = Streams()
va = np.where(S.split == 1)[0]
y = S.y[va]

H = np.concatenate([np.load(CACHE / f"h_{t}.npy")[va] for t in H_TAGS], axis=1)
p_final = np.load(CACHE / "pred_final_prob.npy")[va]
logit = np.log(np.clip(p_final, 1e-6, 1 - 1e-6)
               / np.clip(1 - p_final, 1e-6, 1))
print(f"H {H.shape} loaded ({'+'.join(H_TAGS)}); logit from final ensemble",
      flush=True)

# ---------- interpretable stat dictionary (raw units, from cached arrays) ----------
def raw(stream, name, arr):
    return to_raw(S, stream, name, arr)


inst = S.inst[va].astype("float32")
ln = S.inst_len[va].astype(int)
delay = raw("inst", "delay_days", inst[:, :, channel(S, "inst", "delay_days")])
ratio = inv_slog(inst[:, :, channel(S, "inst", "payment_ratio")], 1.0)
valid = np.arange(120)[None, :] < ln[:, None]


def win_stat(x, fn, k=None, default=0.0):
    out = np.full(len(ln), default)
    for i, l in enumerate(ln):
        if l == 0:
            continue
        lo = max(0, l - k) if k else 0
        seg = x[i, lo:l]
        out[i] = fn(seg) if len(seg) else default
    return out


grid = S.grid[va].astype("float32")
util = grid[:, :, channel(S, "grid", "utilization")]
dpd = raw("grid", "days_past_due",
          grid[:, :, channel(S, "grid", "days_past_due")])
regbad_raw = sum(
    inv_slog(grid[:, :, channel(S, "grid", f"reg_status_{s}")],
             S.meta["grid"]["scales"][f"reg_status_{s}"]["scale"])
    for s in "12345" if f"reg_status_{s}" in S.meta["grid"]["channels"])

act = util > 0


def util_slope(u):
    out = np.zeros(len(u))
    for i in range(len(u)):
        m = act[i]
        if m.sum() < 6:
            continue
        xs = np.where(m)[0]
        out[i] = np.polyfit(xs, u[i, m], 1)[0] * 12  # per year
    return out


reg = S.reg_num[va].astype("float32")
rln = S.reg_len[va].astype(int)
debt = raw("reg", "amount_credit_sum_debt",
           reg[:, :, channel(S, "reg", "amount_credit_sum_debt")])
over = raw("reg", "amount_credit_sum_overdue",
           reg[:, :, channel(S, "reg", "amount_credit_sum_overdue")])
rvalid = np.arange(24)[None, :] < rln[:, None]

papp_cat = S.papp_cat[va]
pln = S.papp_len[va].astype(int)
status_vocab = S.meta["papp"]["vocabs"]["category_contract_status"]
refused_code = status_vocab.get("Refused", -1)
papp_valid = np.arange(20)[None, :] < pln[:, None]
status_idx = S.meta["papp"]["cat_cols"].index("category_contract_status")

STATS = {
    "n_installments": ln.astype(float),
    "mean_delay_all": win_stat(delay, np.mean),
    "mean_delay_last6": win_stat(delay, np.mean, 6),
    "mean_delay_last12": win_stat(delay, np.mean, 12),
    "max_delay_all": win_stat(delay, np.max),
    "max_delay_last12": win_stat(delay, np.max, 12),
    "frac_late_all": win_stat(delay, lambda s: float((s > 0).mean())),
    "frac_late_last6": win_stat(delay, lambda s: float((s > 0).mean()), 6),
    "mean_pay_ratio_last6": win_stat(ratio, np.mean, 6, default=1.0),
    "min_pay_ratio_all": win_stat(ratio, np.min, None, default=1.0),
    "util_mean": np.where(act.sum(1) > 0,
                          util.sum(1) / np.maximum(act.sum(1), 1), 0),
    "util_last_active": np.array(
        [util[i, np.where(act[i])[0][-1]] if act[i].any() else 0
         for i in range(len(va))]),
    "util_slope_per_yr": util_slope(util),
    "max_dpd_12m": dpd[:, -13:].max(axis=1),
    "max_dpd_ever": dpd.max(axis=1),
    "n_regbad_12m": regbad_raw[:, -13:].sum(axis=1),
    "n_regbad_ever": regbad_raw.sum(axis=1),
    "reg_debt_total": np.where(rvalid, debt, 0).sum(axis=1),
    "reg_overdue_total": np.where(rvalid, over, 0).sum(axis=1),
    "n_reg_accounts": rln.astype(float),
    "n_prior_apps": pln.astype(float),
    "n_refused_apps": ((papp_cat[:, :, status_idx] == refused_code)
                       & papp_valid).sum(axis=1).astype(float),
    "history_len_months": np.array(
        [-(np.where(act[i] | (grid[i].any(axis=1)))[0][0] - 96)
         if grid[i].any() else 0 for i in range(len(va))]).astype(float),
}
stat_names = list(STATS)
X_stats = np.column_stack([STATS[k] for k in stat_names])
# winsorize + standardize for probing
Xq = np.clip(X_stats, np.quantile(X_stats, 0.005, axis=0),
             np.quantile(X_stats, 0.995, axis=0))
Xs = (Xq - Xq.mean(0)) / (Xq.std(0) + 1e-9)

# ---------- archetype clustering ----------
sub = np.random.RandomState(0).choice(len(H), 8000, replace=False)
best_k, best_s = None, -1
for k in (6, 8, 10, 12):
    km = KMeans(k, n_init=4, random_state=0).fit(H[sub])
    s = silhouette_score(H[sub], km.labels_, sample_size=4000, random_state=0)
    if s > best_s:
        best_k, best_s = k, s
km = KMeans(best_k, n_init=8, random_state=0).fit(H)
cl = km.labels_
print(f"k={best_k} silhouette={best_s:.3f}", flush=True)

clusters = []
for c in range(best_k):
    m = cl == c
    prof = {k: float(np.median(STATS[k][m])) for k in stat_names}
    clusters.append({"cluster": int(c), "n": int(m.sum()),
                     "default_rate": float(y[m].mean()),
                     "mean_logit": float(logit[m].mean()),
                     "profile_medians": prof})
clusters.sort(key=lambda c: -c["default_rate"])

# ---------- predictive-direction probing ----------
ridge = Ridge(alpha=1.0).fit(H, logit)
d1 = ridge.coef_ / np.linalg.norm(ridge.coef_)
r2_logit = ridge.score(H, logit)
pca = PCA(n_components=6, random_state=0).fit(H)
directions = {"risk_direction": H @ d1}
for i in range(6):
    directions[f"pca_{i}"] = H @ pca.components_[i]
# order PCA dims by |corr with logit|
dir_info = []
for name, proj in directions.items():
    corr = float(np.corrcoef(proj, logit)[0, 1])
    lr = LinearRegression().fit(Xs, proj)
    r2 = lr.score(Xs, proj)
    coefs = sorted(zip(stat_names, lr.coef_), key=lambda t: -abs(t[1]))[:6]
    dir_info.append({"direction": name, "corr_with_logit": corr,
                     "probe_r2": float(r2),
                     "top_stats": [(n, round(float(c), 3)) for n, c in coefs]})
    print(f"{name:15s} corr_logit {corr:+.3f} probe R2 {r2:.3f} "
          f"top: {[(n, round(float(c), 2)) for n, c in coefs[:3]]}", flush=True)

# extreme cases of the least-explained direction that still matters
unexplained = [d for d in dir_info
               if abs(d["corr_with_logit"]) > 0.25 and d["probe_r2"] < 0.5]
extreme_dump = []
for d in unexplained[:2]:
    proj = directions[d["direction"]]
    sgn = np.sign(d["corr_with_logit"])
    idx = np.argsort(-sgn * proj)[:8]
    for i in idx:
        extreme_dump.append({
            "direction": d["direction"], "case_row": int(va[i]),
            "case_id": int(S.case_id[va[i]]), "y": int(y[i]),
            "proj": float(proj[i]), "logit": float(logit[i]),
            "stats": {k: round(float(STATS[k][i]), 2) for k in stat_names}})

# ---------- figures ----------
fig, ax = plt.subplots(figsize=(8, 5))
rates = [c["default_rate"] for c in clusters]
sizes = [c["n"] for c in clusters]
ax.bar(range(best_k), rates,
       width=np.array(sizes) / max(sizes) * 0.9 + 0.05)
ax.axhline(y.mean(), color="r", ls="--", label=f"base rate {y.mean():.3f}")
ax.set_xlabel("archetype (sorted by default rate; bar width ~ size)")
ax.set_ylabel("default rate")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "embed_cluster_rates.png", dpi=120)

try:
    import umap
    emb2 = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0)\
        .fit_transform(H[sub])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(*emb2.T, c=cl[sub], s=2, cmap="tab10")
    axes[0].set_title("behavioral embedding (UMAP), archetypes")
    sc = axes[1].scatter(*emb2.T, c=logit[sub], s=2, cmap="coolwarm")
    plt.colorbar(sc, ax=axes[1])
    axes[1].set_title("colored by model logit")
    fig.tight_layout()
    fig.savefig(FIG / "embed_umap.png", dpi=120)
except Exception as e:  # umap is optional eye-candy
    print("umap skipped:", e, flush=True)

(CACHE / "embed_summary.json").write_text(json.dumps({
    "h_tags": list(H_TAGS), "k": best_k, "silhouette": float(best_s),
    "ridge_r2_h_to_logit": float(r2_logit),
    "clusters": clusters, "directions": dir_info,
    "extreme_cases": extreme_dump, "stat_names": stat_names}))
print(f"ridge R2 h->logit: {r2_logit:.3f}", flush=True)
print("DONE 04c", flush=True)
