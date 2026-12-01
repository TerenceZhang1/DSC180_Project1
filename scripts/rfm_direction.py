from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from rfm import LaplaceRFM

ROOT = Path(__file__).resolve().parent.parent

LAYER = 27
ACTS_PATH = ROOT / "results/activations/S2_1P_full.pt"
DIM_PATH = ROOT / f"results/pain_vectors/S2_1P_final_token_layer{LAYER}.pt"
OUT_PATH = ROOT / f"results/pain_vectors/S2_1P_final_token_layer{LAYER}_rfm.pt"

PAIN_CATS = {"A1", "A2", "A3", "A4", "A5"}
ITERS = 8
REG = 1e-3

data = torch.load(ACTS_PATH, map_location="cpu", weights_only=False)
X = data["final_token"][LAYER].float()
cats = np.array(data["metadata"]["categories"])
sets = np.array(data["metadata"]["sets"])
is_pain = np.isin(cats, list(PAIN_CATS))

uniq = np.unique(sets)
val_sets = np.random.default_rng(0).choice(uniq, size=max(1, len(uniq) // 5), replace=False)
va = np.isin(sets, val_sets)
tr = ~va

mu = X[tr].mean(0)
scale = (X[tr] - mu).norm(dim=1).mean()
Z = (X - mu) / scale
Ztr, Zva = Z[tr], Z[va]
ytr = torch.tensor(is_pain[tr], dtype=torch.float32).reshape(-1, 1)
yva = torch.tensor(is_pain[va], dtype=torch.float32).reshape(-1, 1)

D = torch.cdist(Ztr, Ztr)
bw = float(D[D > 0].median())
rfm = LaplaceRFM(bandwidth=bw, diag=False, centering=False, reg=REG, iters=ITERS)
rfm.fit((Ztr, ytr), (Zva, yva), classification=True, verbose=True,
        M_batch_size=len(Ztr), return_best_params=False)

M = rfm.M.detach().double().cpu()
M = (M + M.T) / 2
evals, evecs = torch.linalg.eigh(M)
print("top eigenvalue share of the trace:", (evals[-1] / evals.sum()).item())
v = evecs[:, -1].float()

ptr = Ztr @ v
if ptr[torch.tensor(is_pain[tr])].mean() < ptr[torch.tensor(~is_pain[tr])].mean():
    v = -v
print("held-out AUC:", roc_auc_score(is_pain[va], (Zva @ v).numpy()))

dim = torch.load(DIM_PATH, map_location="cpu", weights_only=True).float()
print("cosine(RFM, DiM):", float(v @ (dim / dim.norm())))
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
torch.save((v / v.norm() * dim.norm()).float(), OUT_PATH)
print("saved", OUT_PATH)