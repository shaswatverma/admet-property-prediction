"""
07_feature_importance_chart.py
--------------------------------
Step 6 — Feature importance plot for the hERG model.

hERG is chosen for this chart specifically because it's the most universally
recognized ADMET endpoint — every reviewer with any pharma background will
immediately understand what this chart means.

We only plot the 7 interpretable descriptor features (not the 256 fingerprint
bits) since individual fingerprint bits don't have a human-readable meaning
on their own — showing "bit 142 matters" tells a reviewer nothing useful.
"""

import os

import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "outputs"
os.makedirs(f"{OUT}/figures", exist_ok=True)

model = joblib.load(f"{OUT}/herg_model.pkl")

descriptor_names = ["MolWt", "LogP", "TPSA", "HDonors", "HAcceptors", "RotatableBonds", "AromaticRings"]
importances = pd.Series(model.feature_importances_[:7], index=descriptor_names).sort_values()

fig, ax = plt.subplots(figsize=(8, 5))
fig.patch.set_facecolor("#F8F9FA")
ax.set_facecolor("#F8F9FA")

bars = ax.barh(importances.index, importances.values, color="#C0504D", edgecolor="white", linewidth=0.8)
for bar, val in zip(bars, importances.values):
    ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2, f"{val:.3f}",
            va="center", fontsize=9)

ax.set_xlabel("Feature importance (Gini)", fontsize=11)
ax.set_title(
    "Feature importance — hERG cardiotoxicity model\n"
    "(descriptor features only; 256 fingerprint bits omitted for readability)",
    fontsize=11, fontweight="bold"
)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/figures/herg_feature_importance.png", dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()

print("Descriptor importances (of total model importance):")
print(importances.sort_values(ascending=False).to_string())
print(f"\n(Remaining {1 - importances.sum():.1%} of importance is spread across the 256 fingerprint bits)")
print(f"\n✓ Chart saved to {OUT}/figures/herg_feature_importance.png")
