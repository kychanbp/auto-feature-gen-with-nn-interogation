"""Hybrid sequential default model.

Multi-stream encoders (installments, prior apps, registry accounts, monthly
grid) -> pooled behavioral embedding h -> late fusion with current-application
features -> logit. App features touch ONLY the head, so all behavior->score
influence passes through h (interrogation target).

Gate: validation AUC > 0.78.

Usage:
  python 03_train_seq.py --encoder transformer --tag t0
  python 03_train_seq.py --encoder gru --tag g0
  python 03_train_seq.py --smoke            # quick correctness run
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

CACHE = Path.home() / ".cache" / "monee_seq_poc"


# ---------------------------------------------------------------- data
class Streams:
    def __init__(self):
        meta = json.loads((CACHE / "meta.json").read_text())
        self.meta = meta
        idx = pd.read_parquet(CACHE / "case_index.parquet")
        self.y = idx.target_event_flag.to_numpy().astype("float32")
        self.split = idx.split.to_numpy()
        self.case_id = idx.case_id.to_numpy()
        self.inst = np.load(CACHE / "inst.f16.npy")
        self.inst_len = np.load(CACHE / "inst_len.npy")
        self.papp_num = np.load(CACHE / "papp_num.f16.npy")
        self.papp_cat = np.load(CACHE / "papp_cat.i16.npy")
        self.papp_len = np.load(CACHE / "papp_len.npy")
        self.reg_num = np.load(CACHE / "reg_num.f16.npy")
        self.reg_cat = np.load(CACHE / "reg_cat.i16.npy")
        self.reg_len = np.load(CACHE / "reg_len.npy")
        self.grid = np.load(CACHE / "grid.f16.npy")
        self.app_num = np.load(CACHE / "app_num.f16.npy")
        self.app_cat = np.load(CACHE / "app_cat.i16.npy")

    def vocab_sizes(self, stream):
        return [len(v) + 2 for v in self.meta[stream]["vocabs"].values()]

    def batch(self, idxs, device):
        t = lambda a, dt=torch.float32: torch.from_numpy(
            np.ascontiguousarray(a[idxs])).to(device).to(dt)
        return {
            "inst": t(self.inst), "inst_len": t(self.inst_len, torch.long),
            "papp_num": t(self.papp_num), "papp_cat": t(self.papp_cat, torch.long),
            "papp_len": t(self.papp_len, torch.long),
            "reg_num": t(self.reg_num), "reg_cat": t(self.reg_cat, torch.long),
            "reg_len": t(self.reg_len, torch.long),
            "grid": t(self.grid),
            "app_num": t(self.app_num), "app_cat": t(self.app_cat, torch.long),
            "y": t(self.y),
        }


# ---------------------------------------------------------------- model
class AttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Parameter(torch.randn(d) / d ** 0.5)

    def forward(self, x, pad_mask):  # x [B,L,D], pad_mask True where PAD
        score = (x * self.q).sum(-1).masked_fill(pad_mask, -1e9)
        w = torch.softmax(score, dim=1).unsqueeze(-1)
        return (x * w).sum(1)


class SeqEncoder(nn.Module):
    """Shared encoder for event streams and the monthly grid."""

    def __init__(self, n_num, vocab_sizes, max_len, d=96, layers=2, heads=4,
                 dropout=0.1, kind="transformer"):
        super().__init__()
        self.kind = kind
        emb_dims = [min(16, (v + 1) // 2) for v in vocab_sizes]
        self.cat_emb = nn.ModuleList(
            [nn.Embedding(v, e, padding_idx=0) for v, e in zip(vocab_sizes, emb_dims)])
        self.in_proj = nn.Linear(n_num + sum(emb_dims), d)
        self.pos = nn.Embedding(max_len, d)
        if kind == "transformer":
            layer = nn.TransformerEncoderLayer(
                d, heads, dim_feedforward=2 * d, dropout=dropout,
                batch_first=True, norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, layers)
        else:
            self.enc = nn.GRU(d, d, num_layers=layers, batch_first=True,
                              dropout=dropout if layers > 1 else 0.0)
        self.pool = AttnPool(d)
        self.out = nn.Linear(3 * d, d)
        self.empty = nn.Parameter(torch.zeros(d))
        self.d = d

    def forward(self, num, cat=None, lengths=None):
        B, L, _ = num.shape
        x = num
        if cat is not None:
            embs = [e(cat[..., i]) for i, e in enumerate(self.cat_emb)]
            x = torch.cat([num] + embs, dim=-1)
        x = self.in_proj(x) + self.pos.weight[:L].unsqueeze(0)
        if lengths is None:
            lengths = torch.full((B,), L, dtype=torch.long, device=num.device)
        # never fully-masked: clamp to 1 (rows are zeros anyway), fix up below
        eff = lengths.clamp(min=1)
        ar = torch.arange(L, device=num.device).unsqueeze(0)
        pad = ar >= eff.unsqueeze(1)
        if self.kind == "transformer":
            hcat = self.enc(x, src_key_padding_mask=pad)
        else:
            hcat, _ = self.enc(x)
        pooled = self.pool(hcat, pad)
        last = hcat[torch.arange(B, device=num.device), eff - 1]
        keep = (~pad).unsqueeze(-1).float()
        mean = (hcat * keep).sum(1) / keep.sum(1).clamp(min=1)
        out = self.out(torch.cat([pooled, last, mean], dim=-1))
        empty = (lengths == 0).unsqueeze(1)
        return torch.where(empty, self.empty.unsqueeze(0).expand(B, -1), out)


class HybridModel(nn.Module):
    def __init__(self, S, d=96, layers=2, heads=4, dropout=0.1,
                 kind="transformer", h_dim=128):
        super().__init__()
        m = S.meta
        self.enc_inst = SeqEncoder(len(m["inst"]["num_cols"]), [],
                                   m["config"]["L_INST"], d, layers, heads, dropout, kind)
        self.enc_papp = SeqEncoder(len(m["papp"]["num_cols"]), S.vocab_sizes("papp"),
                                   m["config"]["L_PAPP"], d, layers, heads, dropout, kind)
        self.enc_reg = SeqEncoder(len(m["reg"]["num_cols"]), S.vocab_sizes("reg"),
                                  m["config"]["L_REG"], d, layers, heads, dropout, kind)
        self.enc_grid = SeqEncoder(len(m["grid"]["channels"]), [],
                                   m["config"]["N_MONTHS"], d, layers, heads, dropout, kind)
        self.h_proj = nn.Sequential(
            nn.Linear(4 * d + 4, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, h_dim), nn.LayerNorm(h_dim))
        app_emb_dims = [min(16, (v + 1) // 2) for v in S.vocab_sizes("app")]
        self.app_emb = nn.ModuleList(
            [nn.Embedding(v, e, padding_idx=0)
             for v, e in zip(S.vocab_sizes("app"), app_emb_dims)])
        n_app = len(m["app"]["num_cols"]) + sum(app_emb_dims)
        self.app_proj = nn.Sequential(
            nn.Linear(n_app, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, h_dim), nn.LayerNorm(h_dim))
        self.head = nn.Sequential(
            nn.Linear(2 * h_dim, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 1))
        # auxiliary behavior-only head: forces h to be predictive alone
        self.aux_head = nn.Sequential(
            nn.Linear(h_dim, 64), nn.GELU(), nn.Linear(64, 1))
        self.app_dropout = 0.0  # set by trainer; rowwise modality dropout

    def behavioral_embedding(self, b):
        e1 = self.enc_inst(b["inst"], None, b["inst_len"])
        e2 = self.enc_papp(b["papp_num"], b["papp_cat"], b["papp_len"])
        e3 = self.enc_reg(b["reg_num"], b["reg_cat"], b["reg_len"])
        e4 = self.enc_grid(b["grid"], None, None)
        pres = torch.stack([
            (b["inst_len"] > 0).float(), (b["papp_len"] > 0).float(),
            (b["reg_len"] > 0).float(),
            b["grid"].abs().sum((1, 2)).gt(0).float()], dim=1)
        return self.h_proj(torch.cat([e1, e2, e3, e4, pres], dim=-1))

    def app_vector(self, b):
        embs = [e(b["app_cat"][:, i]) for i, e in enumerate(self.app_emb)]
        return self.app_proj(torch.cat([b["app_num"]] + embs, dim=-1))

    def forward(self, b, return_aux=False):
        h = self.behavioral_embedding(b)
        a = self.app_vector(b)
        if self.training and self.app_dropout > 0:
            keep = (torch.rand(a.shape[0], 1, device=a.device)
                    > self.app_dropout).float()
            a = a * keep
        logit = self.head(torch.cat([h, a], dim=-1)).squeeze(-1)
        if return_aux:
            return logit, self.aux_head(h).squeeze(-1)
        return logit


# ---------------------------------------------------------------- training
def evaluate(model, S, idxs, device, bs=4096, return_pred=False, use_aux=False):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(idxs), bs):
            b = S.batch(idxs[i:i + bs], device)
            out = model(b, return_aux=True)
            logit = out[1] if use_aux else out[0]
            preds.append(torch.sigmoid(logit).float().cpu().numpy())
    p = np.concatenate(preds)
    auc = roc_auc_score(S.y[idxs], p)
    return (auc, p) if return_pred else auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="transformer",
                    choices=["transformer", "gru"])
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--pos-weight", type=float, default=1.0)
    ap.add_argument("--aux-weight", type=float, default=0.5)
    ap.add_argument("--app-dropout", type=float, default=0.2)
    ap.add_argument("--pretrain-epochs", type=int, default=0,
                    help="behavior-only epochs (aux loss only) before joint")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="t0")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    S = Streams()
    for name in ("inst", "papp_num", "reg_num", "grid", "app_num"):
        a = getattr(S, name)
        assert np.isfinite(a[:1000].astype("float32")).all(), f"NaN in {name}"

    tr_idx = np.where(S.split == 0)[0]
    va_idx = np.where(S.split == 1)[0]
    if args.smoke:
        tr_idx, va_idx = tr_idx[:8192], va_idx[:4096]
        args.epochs = 2

    model = HybridModel(S, args.d, args.layers, args.heads, args.dropout,
                        args.encoder).to(device)
    model.app_dropout = args.app_dropout
    n_par = sum(p.numel() for p in model.parameters())
    print(f"device={device} encoder={args.encoder} params={n_par/1e6:.2f}M "
          f"train={len(tr_idx)} val={len(va_idx)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=2)
    pw = torch.tensor(args.pos_weight, device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    warmup_steps = 300
    step = 0
    best_auc, best_epoch = 0.0, -1
    rng = np.random.RandomState(args.seed)

    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(tr_idx)
        t0, losses = time.time(), []
        for i in range(0, len(order), args.bs):
            b = S.batch(order[i:i + args.bs], device)
            if step < warmup_steps:
                for g in opt.param_groups:
                    g["lr"] = args.lr * (step + 1) / warmup_steps
            logit, aux = model(b, return_aux=True)
            if epoch < args.pretrain_epochs:
                loss = crit(aux, b["y"])
            else:
                loss = crit(logit, b["y"]) + args.aux_weight * crit(aux, b["y"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(loss.item())
            step += 1
        auc = evaluate(model, S, va_idx, device)
        aux_auc = evaluate(model, S, va_idx, device, use_aux=True)
        lr_now = opt.param_groups[0]["lr"]
        print(f"epoch {epoch:02d} loss {np.mean(losses):.4f} "
              f"val_auc {auc:.5f} aux_auc {aux_auc:.5f} lr {lr_now:.1e} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if epoch < args.pretrain_epochs:
            continue
        sched.step(auc)
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            torch.save({"model": model.state_dict(), "args": vars(args)},
                       CACHE / f"seq_model_{args.tag}.pt")
        elif best_epoch >= 0 and epoch - best_epoch >= args.patience:
            print("early stop", flush=True)
            break
        elif best_epoch < 0:
            best_epoch = epoch  # first post-pretrain epoch anchors patience

    print(f"BEST val_auc {best_auc:.5f} (epoch {best_epoch}) "
          f"GATE(>0.78): {'PASS' if best_auc > 0.78 else 'FAIL'}", flush=True)

    if not args.smoke:
        ck = torch.load(CACHE / f"seq_model_{args.tag}.pt", map_location=device)
        model.load_state_dict(ck["model"])
        all_idx = np.arange(len(S.y))
        _, p = evaluate(model, S, all_idx, device, return_pred=True)
        np.save(CACHE / f"pred_seq_{args.tag}.npy", p)
        aux_val = evaluate(model, S, va_idx, device, use_aux=True)
        print(f"behavior-only (aux head) val_auc {aux_val:.5f}", flush=True)
        (CACHE / f"seq_metrics_{args.tag}.json").write_text(json.dumps(
            {"val_auc": best_auc, "behavior_only_val_auc": aux_val,
             "epoch": best_epoch, "args": vars(args)}))


if __name__ == "__main__":
    main()
