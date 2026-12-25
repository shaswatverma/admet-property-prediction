"""
05_train_clearance.py
-----------------------
Step 4 (Metabolism category) — Train a model to predict hepatocyte clearance.

Clearance measures how fast the liver metabolizes and removes a drug from
the body. This determines dosing frequency and half-life — a drug cleared
too fast never reaches an effective concentration; one cleared too slowly
can accumulate to toxic levels. It's one of the core "will this actually
work as a once-daily pill" questions in drug development.

Dataset: Hepatocyte clearance, AstraZeneca (1,213 compounds), measured in
uL/min per 10^6 cells. Same scaffold-split methodology as the solubility model.
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

sys.path.append("src")
from featurize import featurize_dataframe

DATA = "data"
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)


def scaffold_split(df, smiles_col="Drug", test_size=0.2, seed=42):
    """Same scaffold-based split used for solubility — see 03_train_solubility.py
    for the full explanation of why this is preferred over a random split."""
    scaffolds = {}
    for idx, smiles in df[smiles_col].items():
        mol = Chem.MolFromSmiles(smiles)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if mol else ""
        scaffolds.setdefault(scaffold, []).append(idx)

    groups = sorted(scaffolds.values(), key=len, reverse=True)
    rng = np.random.RandomState(seed)
    rng.shuffle(groups)

    n_test = int(len(df) * test_size)
    test_idx, train_idx = [], []
    for group in groups:
        if len(test_idx) < n_test:
            test_idx.extend(group)
        else:
            train_idx.extend(group)

    return df.loc[train_idx].reset_index(drop=True), df.loc[test_idx].reset_index(drop=True)


print("Loading hepatocyte clearance data (AstraZeneca)...")
data = pd.read_csv(f"{DATA}/cl-hepa.csv")
print(f"Total compounds: {len(data)}")

train_df, test_df = scaffold_split(data, smiles_col="Drug", test_size=0.2)
print(f"Train: {len(train_df)} | Test: {len(test_df)} (scaffold split)")

print("Featurizing molecules (descriptors + Morgan fingerprint)...")
X_train = featurize_dataframe(train_df, smiles_col="Drug")
y_train = train_df["Y"]
X_test = featurize_dataframe(test_df, smiles_col="Drug")
y_test = test_df["Y"]

print("Training Random Forest regressor...")
# Same depth/leaf constraints as the solubility model — keeps the saved
# model small and, empirically, generalizes slightly better on this dataset.
model = RandomForestRegressor(
    n_estimators=150, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)

preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)

print(f"\nResults (scaffold-split test set, n={len(test_df)}):")
print(f"  MAE: {mae:.2f} uL/min/1e6 cells")
print(f"  R²:  {r2:.3f}")
print("\nNote: this is a genuinely hard, low-signal endpoint — published")
print("benchmarks (e.g. Admetica/Chemprop) report R² around 0.1-0.2 on this")
print("exact dataset with a scaffold split, since clearance depends heavily")
print("on metabolic pathways that aren't fully captured by 2D structure alone.")

joblib.dump(model, f"{OUT}/clearance_model.pkl")
print(f"\n✓ Model saved to {OUT}/clearance_model.pkl")
