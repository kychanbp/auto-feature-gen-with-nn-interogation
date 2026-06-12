"""Integrated Gradients attribution over the behavioral sequence inputs.

For ~10K stratified validation cases, attribute the model logit to every
(time step x numeric channel) cell of the four streams. Baseline = zero
arrays (scaled space where 0 = median/imputed). Categorical event channels
are not attributed here (their information is partly mirrored in numeric
status-count grid channels); noted as a limitation.

Outputs: reports/figures/attr_*.png, cache/attr_summary.json
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from poclib import CACHE, Streams, load_model

FIG = Path(__file__).resolve().parent.parent / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
N_SAMPLE = 10000
IG_STEPS = 16
BS = 256
# attribution target: the AUX (behavior-only) logit of the strongest
# behavioral extractor — the pure path from sequences to risk score
TAG = sys.argv[1] if len(sys.argv) > 1 else "g3"

S = Streams()
model, margs, device = load_model(S, TAG)
va = np.where(S.split == 1)[0]
pred = np.load(CACHE / "pred_final_prob.npy")  # stratify by final-system risk

# stratified sample by predicted-risk decile
rng = np.random.RandomState(0)
dec = np.searchsorted(np.quantile(pred[va], np.linspace(0, 1, 11)[1:-1]),
                      pred[va])
sample = np.concatenate([
    rng.choice(va[dec == d], min(N_SAMPLE // 10, (dec == d).sum()),
               replace=False) for d in range(10)])
log_msg = f"IG on {len(sample)} val cases, {IG_STEPS} steps, tag={TAG}"
print(log_msg, flush=True)

STREAMS = ["inst", "grid", "papp_num", "reg_num"]


def ig_batch(idxs):
    b = S.batch(idxs, device)
    inputs = {k: b[k].clone() for k in STREAMS}
    total = {k: torch.zeros_like(inputs[k]) for k in STREAMS}
    for s in range(IG_STEPS):
        alpha = (s + 0.5) / IG_STEPS
        for k in STREAMS:
            b[k] = (alpha * inputs[k]).detach().requires_grad_(True)
        logit = model(b, return_aux=True)[1].sum()  # behavior-only head
        grads = torch.autograd.grad(logit, [b[k] for k in STREAMS])
        for k, g in zip(STREAMS, grads):
            total[k] += g
    return {k: (total[k] / IG_STEPS * inputs[k]).detach().cpu().numpy()
            for k in STREAMS}, b


attr = {k: [] for k in STREAMS}
lens = {"inst": [], "papp_num": [], "reg_num": []}
model.eval()
for i in range(0, len(sample), BS):
    idxs = sample[i:i + BS]
    a, _ = ig_batch(idxs)
    for k in STREAMS:
        attr[k].append(a[k])
    lens["inst"].append(S.inst_len[idxs])
    lens["papp_num"].append(S.papp_len[idxs])
    lens["reg_num"].append(S.reg_len[idxs])
attr = {k: np.concatenate(v) for k, v in attr.items()}
lens = {k: np.concatenate(v) for k, v in lens.items()}
risk = pred[sample]
hi = risk >= np.quantile(risk, 0.9)

summary = {"tag": TAG, "n_sample": int(len(sample)), "streams": {}}

CHANNEL_NAMES = {
    "inst": S.meta["inst"]["num_cols"],
    "grid": S.meta["grid"]["channels"],
    "papp_num": S.meta["papp"]["num_cols"],
    "reg_num": S.meta["reg"]["num_cols"],
}

for k in STREAMS:
    A = np.abs(attr[k])                      # [n, L, C]
    names = CHANNEL_NAMES[k]
    ch_imp = A.sum(axis=1).mean(axis=0)      # mean |IG| per channel
    order = np.argsort(ch_imp)[::-1]
    ranked = [{"channel": names[j], "mean_abs_ig": float(ch_imp[j])}
              for j in order]
    # share of total stream attribution
    tot = ch_imp.sum()
    for r in ranked:
        r["share"] = round(r["mean_abs_ig"] / tot, 4) if tot > 0 else 0.0

    # time profile: events use position-from-end; grid uses calendar month
    if k == "grid":
        t_imp = A.sum(axis=2).mean(axis=0)   # per month -96..0
        t_axis = np.arange(-96, 1)
    else:
        L = A.shape[1]
        ln = lens[k].astype(int)
        t_imp_n = np.zeros(L)
        t_cnt = np.zeros(L)
        per_cell = A.sum(axis=2)             # [n, L]
        for n in range(A.shape[0]):
            if ln[n] == 0:
                continue
            pos_from_end = ln[n] - 1 - np.arange(ln[n])
            t_imp_n[pos_from_end] += per_cell[n, :ln[n]]
            t_cnt[pos_from_end] += 1
        t_imp = np.divide(t_imp_n, np.maximum(t_cnt, 1))
        t_axis = -np.arange(L)               # 0 = most recent event
    summary["streams"][k] = {
        "ranked_channels": ranked,
        "stream_total_mean_abs_ig": float(tot),
        "time_profile": {"axis": t_axis.tolist(),
                         "mean_abs_ig": t_imp.tolist()},
    }

    # figures: channel bar + channel x time heatmap (top 12 channels)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    top = order[:12]
    axes[0].barh([names[j][:28] for j in top][::-1], ch_imp[top][::-1])
    axes[0].set_title(f"{k}: mean |IG| per channel")
    if k == "grid":
        hm = A[:, :, top].mean(axis=0).T
        axes[1].imshow(hm, aspect="auto", cmap="magma",
                       extent=[-96, 0, len(top), 0])
        axes[1].set_xlabel("months before application")
    else:
        L = A.shape[1]
        hm = np.zeros((len(top), L))
        cnt = np.zeros(L)
        ln = lens[k].astype(int)
        for n in range(A.shape[0]):
            if ln[n] == 0:
                continue
            pfe = ln[n] - 1 - np.arange(ln[n])
            hm[:, pfe] += A[n, :ln[n], :][:, top].T
            cnt[pfe] += 1
        hm = hm / np.maximum(cnt, 1)
        m = min(60, L)
        axes[1].imshow(hm[:, :m], aspect="auto", cmap="magma")
        axes[1].set_xlabel("events before application (0 = latest)")
    axes[1].set_yticks(np.arange(len(top)) + 0.5)
    axes[1].set_yticklabels([names[j][:28] for j in top], fontsize=7)
    axes[1].set_title(f"{k}: |IG| channel x time")
    fig.tight_layout()
    fig.savefig(FIG / f"attr_{k}.png", dpi=120)
    plt.close(fig)

# stream-level share + recency comparison hi-risk vs all (installments)
stream_tot = {k: summary["streams"][k]["stream_total_mean_abs_ig"]
              for k in STREAMS}
ssum = sum(stream_tot.values())
summary["stream_shares"] = {k: round(v / ssum, 4)
                            for k, v in stream_tot.items()}
A = np.abs(attr["inst"]).sum(axis=2)
ln = lens["inst"].astype(int)


def recency_curve(mask):
    num, cnt = np.zeros(120), np.zeros(120)
    for n in np.where(mask)[0]:
        if ln[n] == 0:
            continue
        pfe = ln[n] - 1 - np.arange(ln[n])
        num[pfe] += A[n, :ln[n]]
        cnt[pfe] += 1
    return np.divide(num, np.maximum(cnt, 1))


fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(recency_curve(np.ones(len(sample), bool))[:48], label="all")
ax.plot(recency_curve(hi)[:48], label="top risk decile")
ax.set_xlabel("installment events before application (0 = latest)")
ax.set_ylabel("mean |IG|")
ax.legend()
ax.set_title("Attribution recency profile, installments")
fig.tight_layout()
fig.savefig(FIG / "attr_recency_inst.png", dpi=120)

(CACHE / "attr_summary.json").write_text(json.dumps(summary, default=float))
print("stream shares:", summary["stream_shares"], flush=True)
for k in STREAMS:
    top3 = summary["streams"][k]["ranked_channels"][:3]
    print(k, "top:", [(r["channel"], r["share"]) for r in top3], flush=True)
print("DONE 04a", flush=True)
