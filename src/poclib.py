"""Shared access to the model/data code in 03_train_seq.py (digit-prefixed
filename can't be imported directly) plus interrogation helpers."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

_spec = importlib.util.spec_from_file_location(
    "train_seq", Path(__file__).resolve().parent / "03_train_seq.py")
train_seq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train_seq)

Streams = train_seq.Streams
HybridModel = train_seq.HybridModel
evaluate = train_seq.evaluate
CACHE = train_seq.CACHE


def load_model(S, tag="t0", device=None):
    device = device or torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(CACHE / f"seq_model_{tag}.pt", map_location=device)
    a = ck["args"]
    model = HybridModel(S, a["d"], a["layers"], a["heads"], a["dropout"],
                        a["encoder"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, a, device


def predict_proba(model, S, idxs, device, bs=4096):
    return evaluate(model, S, idxs, device, bs=bs, return_pred=True)[1]


# ---------- raw-unit helpers (inverse of the scaling in 01) ----------
def inv_slog(x_scaled, scale):
    v = np.asarray(x_scaled, dtype="float64") * scale
    return np.sign(v) * np.expm1(np.abs(v))


def to_raw(S, stream, name, arr):
    """Invert a channel's stored transform back to raw units."""
    key = "channels" if stream == "grid" else "num_cols"
    sc = S.meta[stream]["scales"][name]
    x = np.asarray(arr, dtype="float64")
    if sc["kind"] == "days":
        return x * sc["scale"] * 365.0
    if sc["kind"] == "raw":
        return x
    return inv_slog(x, sc["scale"])


def channel(S, stream, name):
    """Index of a numeric channel in a stream array."""
    key = {"inst": "num_cols", "papp": "num_cols", "reg": "num_cols",
           "grid": "channels"}[stream]
    return S.meta[stream][key].index(name)


def fwd_slog(x_raw, scale):
    v = np.sign(x_raw) * np.log1p(np.abs(x_raw)) / scale
    return np.clip(v, -5, 5)


class EnsembleScorer:
    """Score (possibly perturbed) behavioral arrays through the full final
    hybrid: NN encoders -> h + NN logits -> LGBM fusion variants -> mean prob.

    IMPORTANT: import lightgbm before torch in the calling script.
    """

    def __init__(self, S, device=None):
        import json as _json

        import lightgbm as lgb
        import pandas as pd

        self.S = S
        self.manifest = _json.loads((CACHE / "final_ensemble.json").read_text())
        self.boosters = {v["name"]: lgb.Booster(
            model_file=str(CACHE / v["model_file"]))
            for v in self.manifest["variants"]}
        tags = set()
        for v in self.manifest["variants"]:
            tags |= set(v["h_tags"]) | set(v["stack_tags"])
        self.tags = sorted(tags)
        self.models = {}
        self.device = device or torch.device(
            "mps" if torch.backends.mps.is_available() else "cpu")
        for t in self.tags:
            self.models[t] = load_model(S, t, self.device)[0]
        # constant app block, identical construction to 03c
        idx = pd.read_parquet(CACHE / "case_index.parquet")
        app = pd.read_parquet(
            Path(__file__).resolve().parent.parent / "agent-race-data"
            / "train.parquet").set_index("case_id")
        app = app.loc[idx.case_id].drop(
            columns=["target_event_flag"]).reset_index(drop=True)
        for c in app.columns:
            if not pd.api.types.is_numeric_dtype(app[c]):
                app[c] = app[c].astype("category")
        self.app = app
        self.pd = pd

    def nn_outputs(self, idxs, overrides=None, bs=2048):
        """h and main logit per tag for given case rows, with optional array
        overrides {key: full_sample_array} indexed like idxs."""
        outs = {t: {"h": [], "logit": []} for t in self.tags}
        with torch.no_grad():
            for i in range(0, len(idxs), bs):
                b = self.S.batch(idxs[i:i + bs], self.device)
                if overrides:
                    for k, arr in overrides.items():
                        dt = (torch.long if arr.dtype.kind in "iu"
                              else torch.float32)
                        b[k] = torch.from_numpy(
                            np.ascontiguousarray(arr[i:i + bs])
                        ).to(self.device).to(dt)
                for t, m in self.models.items():
                    h = m.behavioral_embedding(b)
                    a = m.app_vector(b)
                    logit = m.head(torch.cat([h, a], dim=-1)).squeeze(-1)
                    outs[t]["h"].append(h.float().cpu().numpy())
                    outs[t]["logit"].append(
                        torch.sigmoid(logit).float().cpu().numpy())
        return {t: {k: np.concatenate(v) for k, v in d.items()}
                for t, d in outs.items()}

    def score(self, idxs, overrides=None):
        nn = self.nn_outputs(idxs, overrides)
        app = self.app.iloc[idxs].reset_index(drop=True)
        probs = []
        for v in self.manifest["variants"]:
            parts = [app]
            for t in v["h_tags"]:
                H = nn[t]["h"]
                parts.append(self.pd.DataFrame(
                    H, columns=[f"h{t}_{j}" for j in range(H.shape[1])]))
            for t in v["stack_tags"]:  # match training: log of NN probability
                parts.append(self.pd.DataFrame(
                    {f"nn_{t}": np.log(np.clip(nn[t]["logit"], 1e-6, 1 - 1e-6))}))
            X = self.pd.concat(parts, axis=1)
            booster = self.boosters[v["name"]]
            probs.append(booster.predict(
                X, num_iteration=v["best_iter"]))
        return np.mean(probs, axis=0)
