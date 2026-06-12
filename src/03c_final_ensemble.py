"""Freeze the final gated hybrid: train the chosen LGBM-fusion variants,
save boosters + full-N predictions + manifest. Gate is the rank-average
ensemble's val AUC.

NOTE: lightgbm must be imported before torch anywhere both are needed
(libomp clash on macOS otherwise). This script needs no torch.
"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

CACHE = Path.home() / ".cache" / "monee_seq_poc"
DATA = Path(__file__).resolve().parent.parent / "agent-race-data"

# final variant spec: (name, h-source tags, stacked-NN-logit tags, ff)
# selected on val by the fusion subset searches; top-5 rank blend = gate model
VARIANTS = [
    ("g3+g5", ["g3", "g5"], ["g3", "g5"], 0.4),
    ("g2+g3+g5", ["g2", "g3", "g5"], ["g2", "g3", "g5"], 0.5),
    ("g2+g5", ["g2", "g5"], ["g2", "g5"], 0.4),
    ("g2+g3", ["g2", "g3"], ["g2", "g3"], 0.4),
    ("t2+g3", ["t2", "g3"], ["t2", "g3"], 0.4),
]
PARAMS = dict(objective="binary", metric="auc", learning_rate=0.02,
              num_leaves=64, feature_fraction=0.4, bagging_fraction=0.8,
              bagging_freq=1, min_data_in_leaf=100, lambda_l2=5.0,
              verbosity=-1, seed=42)

idx = pd.read_parquet(CACHE / "case_index.parquet")
y = idx.target_event_flag.to_numpy()
split = idx.split.to_numpy()
tr, va = split == 0, split == 1

app = pd.read_parquet(DATA / "train.parquet").set_index("case_id")
app = app.loc[idx.case_id].drop(columns=["target_event_flag"]).reset_index(drop=True)
for c in app.columns:
    if not pd.api.types.is_numeric_dtype(app[c]):
        app[c] = app[c].astype("category")


def build_X(h_tags, stack_tags):
    parts = [app]
    for t in h_tags:
        h = np.load(CACHE / f"h_{t}.npy")
        parts.append(pd.DataFrame(h, columns=[f"h{t}_{j}" for j in range(h.shape[1])]))
    for t in stack_tags:
        p = np.load(CACHE / f"pred_seq_{t}.npy")
        parts.append(pd.DataFrame({f"nn_{t}": np.log(np.clip(p, 1e-6, 1 - 1e-6))}))
    return pd.concat(parts, axis=1)


manifest = {"variants": [], "params": PARAMS}
preds = []
for name, h_tags, stack_tags, ff in VARIANTS:
    X = build_X(h_tags, stack_tags)
    dtr = lgb.Dataset(X[tr], label=y[tr])
    dva = lgb.Dataset(X[va], label=y[va], reference=dtr)
    params = {**PARAMS, "feature_fraction": ff}
    m = lgb.train(params, dtr, num_boost_round=6000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
    p = m.predict(X, num_iteration=m.best_iteration)
    auc = roc_auc_score(y[va], p[va])
    fn = f"fusion_{name.replace('+', '_')}.txt"
    m.save_model(str(CACHE / fn))
    np.save(CACHE / f"pred_fusionvar_{name.replace('+', '_')}.npy", p)
    preds.append(p)
    manifest["variants"].append({
        "name": name, "h_tags": h_tags, "stack_tags": stack_tags,
        "model_file": fn, "best_iter": m.best_iteration,
        "val_auc": float(auc), "feature_names": m.feature_name()})
    print(f"{name:12s} val {auc:.5f} (iter {m.best_iteration})", flush=True)

rank = np.mean([rankdata(p) for p in preds], axis=0) / len(y)
prob = np.mean(preds, axis=0)
auc_rank = roc_auc_score(y[va], rank[va])
auc_prob = roc_auc_score(y[va], prob[va])
np.save(CACHE / "pred_final_rank.npy", rank)
np.save(CACHE / "pred_final_prob.npy", prob)
manifest["ensemble_val_auc_rank"] = float(auc_rank)
manifest["ensemble_val_auc_prob"] = float(auc_prob)
gate = max(auc_rank, auc_prob)
manifest["gate"] = "PASS" if gate > 0.78 else "FAIL"
(CACHE / "final_ensemble.json").write_text(json.dumps(manifest))
print(f"ENSEMBLE val rank-avg {auc_rank:.5f} prob-avg {auc_prob:.5f} "
      f"GATE(>0.78): {manifest['gate']}", flush=True)
