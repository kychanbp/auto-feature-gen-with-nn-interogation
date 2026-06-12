"""Baseline: LightGBM on current-application features only (train.parquet).

Uses the same 70/15/15 split as the sequential model. This is the "what you
have today" reference row of the final AUC table.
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
app = pd.read_parquet(DATA / "train.parquet").set_index("case_id")
app = app.loc[idx.case_id]
y = idx.target_event_flag.to_numpy()
split = idx.split.to_numpy()

X = app.drop(columns=["target_event_flag"])
for c in X.columns:
    if not pd.api.types.is_numeric_dtype(X[c]):
        X[c] = X[c].astype("category")

dtrain = lgb.Dataset(X[split == 0], label=y[split == 0])
dval = lgb.Dataset(X[split == 1], label=y[split == 1], reference=dtrain)

params = dict(objective="binary", metric="auc", learning_rate=0.05,
              num_leaves=64, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, min_data_in_leaf=100, verbosity=-1, seed=42)
model = lgb.train(params, dtrain, num_boost_round=3000, valid_sets=[dval],
                  callbacks=[lgb.early_stopping(100, verbose=False),
                             lgb.log_evaluation(200)])

pred = model.predict(X, num_iteration=model.best_iteration)
auc_val = roc_auc_score(y[split == 1], pred[split == 1])
auc_hold = roc_auc_score(y[split == 2], pred[split == 2])
print(f"BASELINE app-only LGBM: best_iter={model.best_iteration} "
      f"val AUC={auc_val:.5f} holdout AUC={auc_hold:.5f}")

np.save(CACHE / "pred_baseline.npy", pred)
model.save_model(str(CACHE / "baseline_lgbm.txt"))
(CACHE / "baseline_metrics.json").write_text(json.dumps(
    {"val_auc": auc_val, "holdout_auc": auc_hold,
     "best_iter": model.best_iteration}))
