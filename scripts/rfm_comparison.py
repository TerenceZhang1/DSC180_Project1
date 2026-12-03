from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PV = ROOT / "results/pain_vectors"

dim = pd.read_csv(PV / 'layer_curves.csv')
dim = dim[(dim['dataset'] == 'S2_1P') & (dim['extraction'] == 'final_token')]
rfm = pd.read_csv(PV / 'layer_curves_rfm.csv')
rfm = rfm[(rfm['dataset'] == 'S2_1P') & (rfm['extraction'] == 'final_token')]
dim = dim[['layer', 'auc', 'auc_std']].rename(columns={'auc': 'auc_dim', 'auc_std': 'auc_std_dim'})
rfm = rfm[['layer', 'auc', 'auc_std', 'cos_rfm_dim']].rename(columns={'auc': 'auc_rfm', 'auc_std': 'auc_std_rfm'})

both = dim.merge(rfm, on='layer', how='inner').sort_values('layer')
both['diff'] = both['auc_rfm'] - both['auc_dim']
print(f"\nmean difference (RFM - DiM): {both['diff'].mean():+.3f}")
print(f"layers where RFM is higher: {(both['diff'] > 0).sum()} of {len(both)}")
print("max cosine:", both['cos_rfm_dim'].max(), "at layer:", both.loc[both['cos_rfm_dim'].idxmax(), 'layer'],
      "\nmin cosine:", both['cos_rfm_dim'].min(), "at layer:", both.loc[both['cos_rfm_dim'].idxmin(), 'layer'])

fig, ax = plt.subplots(figsize=(8, 6))
for name, label in [("dim", "DiM"), ("rfm", "RFM")]:
    ax.plot(both.layer, both[f"auc_{name}"], marker="o", label=label)
ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
ax.set_xlabel("layer")
ax.set_ylabel("AUC")
ax.set_title("S2 1P, final token")
ax.legend()
fig.tight_layout()
plt.show()
# fig.savefig(PV / "figures" / "layer_curves_comparison.png", dpi=150)
# both.to_csv(PV / "layer_curves_comparison.csv", index=False)
# print('saved plot and table')