"""Final evaluation: how much of the behavioral increment do the derived
features capture?

Rows (holdout AUC):
  1. app-only LGBM            (baseline, from 02)
  2. hybrid sequential model  (ceiling, from 03)
  3. app + derived LGBM       (headline)
  4. derived-only LGBM        (diagnostic)

Gap closure = (app+derived - app_only) / (hybrid - app_only) on holdout.
Derived features come from cache/derived_features.parquet (built by 05).
"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DATA = Path(__file__).resolve().parent.parent / "agent-race-data"
CACHE = Path.home() / ".cache" / "monee_seq_poc"

idx = pd.read_parquet(CACHE / "case_index.parquet")
y = idx.target_event_flag.to_numpy()
split = idx.split.to_numpy()
va, ho = split == 1, split == 2

feats = pd.read_parquet(CACHE / "derived_features.parquet")
feats = feats.set_index("case_id").reindex(idx.case_id).reset_index()
assert (feats.case_id.to_numpy() == idx.case_id.to_numpy()).all()
F = feats.drop(columns=["case_id"])
print(f"{F.shape[1]} derived features", flush=True)

app = pd.read_parquet(DATA / "train.parquet").set_index("case_id")
app = app.loc[idx.case_id].drop(columns=["target_event_flag"]).reset_index(drop=True)
for c in app.columns:
    if not pd.api.types.is_numeric_dtype(app[c]):
        app[c] = app[c].astype("category")

PARAMS = dict(objective="binary", metric="auc", learning_rate=0.05,
              num_leaves=64, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, min_data_in_leaf=100, verbosity=-1, seed=42)


def run_lgbm(X, label):
    dtr = lgb.Dataset(X[split == 0], label=y[split == 0])
    dva = lgb.Dataset(X[va], label=y[va], reference=dtr)
    m = lgb.train(PARAMS, dtr, num_boost_round=3000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    p = m.predict(X, num_iteration=m.best_iteration)
    res = {"val_auc": roc_auc_score(y[va], p[va]),
           "holdout_auc": roc_auc_score(y[ho], p[ho]),
           "best_iter": m.best_iteration}
    print(f"{label:20s} val {res['val_auc']:.5f} holdout {res['holdout_auc']:.5f}",
          flush=True)
    imp = pd.DataFrame({"feature": m.feature_name(),
                        "gain": m.feature_importance("gain")})
    return res, imp.sort_values("gain", ascending=False)


base = json.loads((CACHE / "baseline_metrics.json").read_text())
# the gated hybrid = rank-average ensemble frozen by 03c
p_seq = np.load(CACHE / "pred_final_rank.npy")
seq = {"val_auc": roc_auc_score(y[va], p_seq[va]),
       "holdout_auc": roc_auc_score(y[ho], p_seq[ho])}

both = pd.concat([app, F], axis=1)
res_combo, imp_combo = run_lgbm(both, "app+derived")
res_dern, imp_dern = run_lgbm(F.copy(), "derived-only")

gap = {}
for s in ("val_auc", "holdout_auc"):
    denom = seq[s] - base[s]
    gap[s] = (res_combo[s] - base[s]) / denom if abs(denom) > 1e-9 else None

table = {
    "app_only_lgbm": base, "hybrid_seq_model": seq,
    "app_plus_derived_lgbm": res_combo, "derived_only_lgbm": res_dern,
    "gap_closure": gap,
}
(CACHE / "final_eval.json").write_text(json.dumps(table, default=float))
imp_combo.to_csv(CACHE / "imp_app_plus_derived.csv", index=False)
imp_dern.to_csv(CACHE / "imp_derived_only.csv", index=False)

print("\n=== FINAL AUC TABLE ===", flush=True)
for k, v in table.items():
    print(k, json.dumps(v, default=lambda x: round(float(x), 5)), flush=True)
print("\nTop derived features in app+derived model:", flush=True)
print(imp_combo[imp_combo.feature.isin(F.columns)].head(15).to_string(index=False),
      flush=True)
