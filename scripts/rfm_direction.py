from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from rfm import LaplaceRFM

ROOT = Path(__file__).resolve().parent.parent

PAIN_CATS = {"A1", "A2", "A3", "A4", "A5"}
ITERS = 8
REG = 1e-3
LAYERS = 28
ACTS_PATH = ROOT / "results/activations/S2_1P_full.pt"

data = torch.load(ACTS_PATH, map_location="cpu", weights_only=False)
cats = np.array(data["metadata"]["categories"])
sets = np.array(data["metadata"]["sets"])
is_pain = np.isin(cats, list(PAIN_CATS))
unique_sets = np.array(sorted(set(sets)))
folds = list(KFold(5, shuffle=True, random_state=42).split(unique_sets))

def fit_direction(Xtr, pain_tr):
    mu = Xtr.mean(0)
    Z = (Xtr - mu) / (Xtr - mu).norm(dim=1).mean()
    y = torch.tensor(pain_tr, dtype=torch.float32).reshape(-1, 1)
    D = torch.cdist(Z, Z)
    bw = float(D[D > 0].median())
    rfm = LaplaceRFM(bandwidth=bw, diag=False, centering=False, reg=REG, iters=ITERS)
    rfm.fit((Z, y), (Z, y), classification=True, verbose=False,
            M_batch_size=len(Z), return_best_params=False)
    M = rfm.M.detach().double().cpu()
    M = (M + M.T) / 2
    evals, evecs = torch.linalg.eigh(M)
    importance = (evals[-1] / evals.sum()).item()
    v = evecs[:, -1].float()
    p = Z @ v
    if p[torch.tensor(pain_tr)].mean() < p[~torch.tensor(pain_tr)].mean():
        v = -v
        
    return v, importance

rows = []
for LAYER in range(0, LAYERS):
    DIM_PATH = ROOT / f"results/pain_vectors/S2_1P_final_token_layer{LAYER}.pt"
    OUT_PATH = ROOT / f"results/pain_vectors/S2_1P_final_token_layer{LAYER}_rfm.pt"

    X = data["final_token"][LAYER].float()

    scores = []
    for train, test in folds:
        tr = np.isin(sets, unique_sets[train])
        te = np.isin(sets, unique_sets[test])
        v = fit_direction(X[tr], is_pain[tr])[0]
        scores.append(roc_auc_score(is_pain[te], (X[te] @ v).numpy()))
    
    v, importance = fit_direction(X, is_pain)

    dim = torch.load(DIM_PATH, map_location="cpu", weights_only=True).float()
    cos_sim = float(v @ (dim / dim.norm()))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("layer:", LAYER, "importance:", importance, "\ncos_sim:", cos_sim)
    torch.save((v / v.norm() * dim.norm()).float(), OUT_PATH)
    print("saved", OUT_PATH)

    rows.append(["S2_1P", "final_token", LAYER, np.mean(scores), np.std(scores), cos_sim])

OUT_CSV = ROOT / "results/pain_vectors/layer_curves_rfm.csv"
results = pd.DataFrame(rows, columns=["dataset", "extraction", "layer", "auc", "auc_std", "cos_rfm_dim"])
results.to_csv(OUT_CSV, index=False)
print("saved", OUT_CSV)