"""
06_predict_new_molecule.py
----------------------------
Step 5 — The "product" moment: paste in any molecule's SMILES string and get
back a mini ADMET risk profile, combining all three trained models.

This is what makes the project feel like a real tool rather than three
disconnected notebooks — it's the same kind of triage screen a computational
chemist runs before deciding whether a candidate molecule is worth
synthesizing and testing in the lab.
"""

import sys
import os
import joblib
import pandas as pd

sys.path.append("src")
from featurize import featurize_dataframe

OUT = "outputs"


def get_admet_profile(smiles, name=None):
    """Run one molecule through all three trained models and return a
    plain-language summary dict."""
    df = pd.DataFrame({"Drug": [smiles]})
    features = featurize_dataframe(df, smiles_col="Drug")

    solubility_model = joblib.load(f"{OUT}/solubility_model.pkl")
    herg_model = joblib.load(f"{OUT}/herg_model.pkl")
    clearance_model = joblib.load(f"{OUT}/clearance_model.pkl")

    solubility_pred = solubility_model.predict(features)[0]
    herg_prob = herg_model.predict_proba(features)[0][1]
    clearance_pred = clearance_model.predict(features)[0]

    # Plain-language risk bands, not just raw numbers
    if solubility_pred > -2:
        sol_band = "Good (highly soluble)"
    elif solubility_pred > -4:
        sol_band = "Moderate"
    else:
        sol_band = "Poor (low solubility — may need formulation work)"

    if herg_prob < 0.3:
        herg_band = "Low risk"
    elif herg_prob < 0.6:
        herg_band = "Moderate risk — flag for follow-up assay"
    else:
        herg_band = "High risk — likely hERG liability"

    if clearance_pred < 20:
        clear_band = "Low clearance (long half-life)"
    elif clearance_pred < 60:
        clear_band = "Moderate clearance"
    else:
        clear_band = "High clearance (short half-life — may need frequent dosing)"

    return {
        "Name": name or "unnamed",
        "SMILES": smiles,
        "Solubility (log mol/L)": round(float(solubility_pred), 2),
        "Solubility assessment": sol_band,
        "hERG blocking probability": round(float(herg_prob), 3),
        "hERG risk assessment": herg_band,
        "Hepatocyte clearance (uL/min/1e6 cells)": round(float(clearance_pred), 1),
        "Clearance assessment": clear_band,
    }


def print_profile(profile):
    print(f"\n{'=' * 55}")
    print(f"ADMET Profile — {profile['Name']}")
    print(f"{'=' * 55}")
    print(f"SMILES: {profile['SMILES']}")
    print(f"\n  Solubility:  {profile['Solubility (log mol/L)']} log(mol/L)")
    print(f"               {profile['Solubility assessment']}")
    print(f"\n  hERG risk:   {profile['hERG blocking probability']} probability")
    print(f"               {profile['hERG risk assessment']}")
    print(f"\n  Clearance:   {profile['Hepatocyte clearance (uL/min/1e6 cells)']} uL/min/1e6 cells")
    print(f"               {profile['Clearance assessment']}")


if __name__ == "__main__":
    # Sanity check on well-known drugs — SMILES from PubChem
    test_molecules = [
        ("Caffeine", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
        ("Aspirin", "CC(=O)OC1=CC=CC=C1C(=O)O"),
        ("Ibuprofen", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"),
        ("Diphenhydramine", "CN(C)CCOC(C1=CC=CC=C1)C1=CC=CC=C1"),  # known mild hERG signal
    ]

    all_profiles = []
    for name, smiles in test_molecules:
        profile = get_admet_profile(smiles, name=name)
        print_profile(profile)
        all_profiles.append(profile)

    # Save as a CSV table for the README
    pd.DataFrame(all_profiles).to_csv(f"{OUT}/example_predictions.csv", index=False)
    print(f"\n✓ Example predictions saved to {OUT}/example_predictions.csv")
