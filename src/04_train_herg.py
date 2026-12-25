"""
04_train_herg.py
------------------
Step 3 (Toxicity category) — Train a model to predict hERG cardiotoxicity.

The hERG (human Ether-a-go-go-Related Gene) potassium channel is critical for
the heart's electrical rhythm. Drugs that block it can cause fatal arrhythmias
(Torsades de Pointes) — this is one of the most common reasons drugs get pulled
from the market post-approval, and screening for it is a mandatory checkpoint
in every pharma company's early discovery pipeline.

Dataset: NCATS hERG panel (8,993 compounds total across train + held-out
validation), sourced from BindingDB, ChEMBL, and NCATS's own flux assay.
Label: 1 = blocks the channel at <10uM (a "blocker"), 0 = does not.
"""

import os
import sys

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

sys.path.append("src")
from featurize import featurize_dataframe

DATA = "data"
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

print("Loading hERG cardiotoxicity data (NCATS panel)...")
train_df = pd.read_csv(f"{DATA}/herg_training_raw.csv")
val_df = pd.read_csv(f"{DATA}/herg_validation_raw.csv")
print(f"Train: {len(train_df)} | Validation (held-out): {len(val_df)}")
print(f"Train class balance: {train_df['activity'].value_counts().to_dict()}")

print("Featurizing molecules (descriptors + Morgan fingerprint)...")
X_train = featurize_dataframe(train_df, smiles_col="smiles")
y_train = train_df["activity"]
X_val = featurize_dataframe(val_df, smiles_col="smiles")
y_val = val_df["activity"]

print("Training Random Forest classifier (class-balanced)...")
# Constrained depth/leaf size for two reasons: (1) unconstrained trees exceed
# GitHub's 100MB file limit, and (2) empirically these constraints *improve*
# validation AUC here (0.85 vs 0.81 unconstrained) by reducing overfitting to
# the training set's class imbalance (2,164 blockers vs 5,990 non-blockers).
model = RandomForestClassifier(
    n_estimators=150, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1,
    class_weight="balanced"
)
model.fit(X_train, y_train)

probs = model.predict_proba(X_val)[:, 1]
preds = model.predict(X_val)

auc = roc_auc_score(y_val, probs)
print(f"\nResults (held-out validation set, n={len(val_df)}):")
print(f"  ROC-AUC: {auc:.3f}")
print(classification_report(y_val, preds, target_names=["Non-blocker", "Blocker"]))

joblib.dump(model, f"{OUT}/herg_model.pkl")
print(f"✓ Model saved to {OUT}/herg_model.pkl")
