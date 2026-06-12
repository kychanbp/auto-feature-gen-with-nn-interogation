"""LGBM late-fusion head: raw app features + frozen behavioral embedding h.

The sequence encoders stay the (blackbox NN) behavioral bottleneck — every
behavior->score path passes through h. Only the fusion head changes from MLP
to LightGBM, which handles the tabular app side better. Architecture freedom
per POC_PLAN; gate is evaluated on this hybrid's val AUC.

Usage: 03b_fusion_lgbm.py tag1 [tag2 ...]   (concat h from several checkpoints)
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CACHE = Path.home() / ".cache" / "monee_seq_poc"
DATA = Path(__file__).resolve().parent.parent / "agent-race-data"
TAGS = [a for a in sys.argv[1:] if not a.startswith("-")] or ["t2"]

idx = pd.read_parquet(CACHE / "case_index.parquet")
y = idx.target_event_flag.to_numpy().astype("float32")
split = idx.split.to_numpy()
va, ho = split == 1, split == 2

H_parts = []
for tag in TAGS:
    hp = CACHE / f"h_{tag}.npy"
    assert hp.exists(), f"run 03h_extract_h.py {tag} first"
    H_parts.append(np.load(hp))
H = np.concatenate(H_parts, axis=1)

app = pd.read_parquet(DATA / "train.parquet").set_index("case_id")
app = app.loc[idx.case_id].drop(columns=["target_event_flag"]).reset_index(drop=True)
for c in app.columns:
    if not pd.api.types.is_numeric_dtype(app[c]):
        app[c] = app[c].astype("category")
Hdf = pd.DataFrame(H, columns=[f"h{t}_{j}" for t in TAGS
                               for j in range(H.shape[1] // len(TAGS))])
parts = [app, Hdf]
if "--stack" in sys.argv:  # NN main-head probabilities as stacking features
    for tag in TAGS:
        pp = CACHE / f"pred_seq_{tag}.npy"
        if pp.exists():
            parts.append(pd.DataFrame({f"nnlogit_{tag}":
                np.log(np.clip(np.load(pp), 1e-6, 1 - 1e-6))}))
X = pd.concat(parts, axis=1)

# tuned on val via the fusion sweep (lr/leaves/ff/l2)
params = dict(objective="binary", metric="auc", learning_rate=0.02,
              num_leaves=64, feature_fraction=0.4, bagging_fraction=0.8,
              bagging_freq=1, min_data_in_leaf=100, lambda_l2=5.0,
              verbosity=-1, seed=42)
dtr = lgb.Dataset(X[split == 0], label=y[split == 0])
dva = lgb.Dataset(X[va], label=y[va], reference=dtr)
m = lgb.train(params, dtr, num_boost_round=6000, valid_sets=[dva],
              callbacks=[lgb.early_stopping(150, verbose=False),
                         lgb.log_evaluation(500)])
p = m.predict(X, num_iteration=m.best_iteration)
auc_val = roc_auc_score(y[va], p[va])
# holdout is evaluated exactly once, in 06_tabular_eval — not here
tagstr = "+".join(TAGS)
print(f"FUSION-LGBM[{tagstr}] best_iter={m.best_iteration} "
      f"val AUC={auc_val:.5f} "
      f"GATE(>0.78): {'PASS' if auc_val > 0.78 else 'FAIL'}", flush=True)
np.save(CACHE / f"pred_fusion_{tagstr}.npy", p)
m.save_model(str(CACHE / f"fusion_lgbm_{tagstr}.txt"))
(CACHE / f"fusion_metrics_{tagstr}.json").write_text(json.dumps(
    {"val_auc": auc_val, "tags": TAGS, "best_iter": m.best_iteration}))
