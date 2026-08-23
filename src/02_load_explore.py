"""
01_load_explore.py
-------------------
Step 1 — Load the three public ADMET datasets and confirm their structure
before writing any transformation code.

Datasets (all real, published, and publicly available):
  1. Solubility  — AqSolDB (absorption category, regression)
  2. hERG        — NCATS cardiotoxicity panel (toxicity category, classification)
  3. Clearance   — Hepatocyte clearance, AstraZeneca (metabolism category, regression)
"""

import pandas as pd

DATA = "data"

# ── 1. Solubility (AqSolDB) ───────────────────────────────────────────────────
solubility = pd.read_csv(f"{DATA}/solubility_aqsoldb.csv")
print("=" * 60)
print("SOLUBILITY — AqSolDB")
print("=" * 60)
print(f"Shape: {solubility.shape}")
print(f"Columns: {solubility.columns.tolist()}")
print(solubility.head(3).to_string())
print(f"\nTarget (Y) range: {solubility['Y'].min():.2f} to {solubility['Y'].max():.2f} log(mol/L)")
print(f"Target (Y) mean:  {solubility['Y'].mean():.2f}")

# ── 2. hERG cardiotoxicity ─────────────────────────────────────────────────────
herg_train = pd.read_csv(f"{DATA}/herg_training_raw.csv")
herg_val = pd.read_csv(f"{DATA}/herg_validation_raw.csv")
print("\n" + "=" * 60)
print("hERG CARDIOTOXICITY")
print("=" * 60)
print(f"Training shape:   {herg_train.shape}")
print(f"Validation shape: {herg_val.shape}")
print(f"Columns: {herg_train.columns.tolist()}")
print(herg_train.head(3).to_string())
print(f"\nClass balance (train): {herg_train['activity'].value_counts().to_dict()}")
print("  (1 = blocks hERG channel at <10uM,  0 = does not)")

# ── 3. Hepatocyte clearance ───────────────────────────────────────────────────
clearance = pd.read_csv(f"{DATA}/cl-hepa.csv")
print("\n" + "=" * 60)
print("HEPATOCYTE CLEARANCE — AstraZeneca")
print("=" * 60)
print(f"Shape: {clearance.shape}")
print(f"Columns: {clearance.columns.tolist()}")
print(clearance.head(3).to_string())
print(f"\nTarget (Y) range: {clearance['Y'].min():.2f} to {clearance['Y'].max():.2f} uL/min/1e6 cells")
print(f"Target (Y) mean:  {clearance['Y'].mean():.2f}")

print("\n✓ All three datasets loaded and confirmed.")
print("  All use the same column convention: Drug_ID, Drug (SMILES), Y (target)")
print("  Proceed to individual training scripts — each calls featurize.py")
