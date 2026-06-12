"""Extract the behavioral embedding h for all cases from a checkpoint.
torch-only process (lightgbm must not be imported here: libomp clash on macOS).

Usage: 03h_extract_h.py tag [tag ...]   ; POC_CPU=1 to avoid MPS contention.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from poclib import CACHE, Streams, load_model

S = Streams()
device = torch.device("cpu") if os.environ.get("POC_CPU") == "1" else None
for tag in sys.argv[1:]:
    out = CACHE / f"h_{tag}.npy"
    if out.exists():
        print(f"h[{tag}] cached", flush=True)
        continue
    model, margs, dev = load_model(S, tag, device=device)
    hs = []
    with torch.no_grad():
        for i in range(0, len(S.y), 4096):
            b = S.batch(np.arange(i, min(i + 4096, len(S.y))), dev)
            hs.append(model.behavioral_embedding(b).float().cpu().numpy())
    H = np.concatenate(hs)
    np.save(out, H)
    print(f"h[{tag}] computed {H.shape}", flush=True)
