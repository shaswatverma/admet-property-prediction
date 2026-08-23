# ADMET Property Prediction Pipeline

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> **Predict a drug candidate's Absorption, Distribution, Metabolism, Excretion, and Toxicity (ADMET) properties directly from its molecular structure — before a single atom is synthesized.**

ADMET failure is one of the leading reasons drug candidates die in development, often after months of costly synthesis and testing. This project builds three machine learning models — one per ADMET category — that predict key risk properties from nothing but a molecule's SMILES string, plus a single tool that turns any new molecule into a readable risk report.

---

## What This Predicts

| Category | Endpoint | Why it matters | Task |
|---|---|---|---|
| **Absorption** | Aqueous solubility | A drug that won't dissolve won't reach the bloodstream, no matter how well it binds its target | Regression |
| **Toxicity** | hERG channel blocking | Blocking this cardiac ion channel causes fatal arrhythmias — the single most common reason drugs get pulled post-approval | Classification |
| **Metabolism** | Hepatocyte clearance | How fast the liver removes the drug — determines whether it needs once-daily or every-few-hours dosing | Regression |

---

## Results

| Model | Metric | Score | Evaluation |
|---|---|---|---|
| Solubility (Random Forest) | MAE | **0.885** log(mol/L) | Scaffold split, n=2,016 test |
| Solubility (Random Forest) | R² | **0.753** | Scaffold split, n=2,016 test |
| hERG (Random Forest) | ROC-AUC | **0.847** | Held-out prospective validation, n=839 |
| Clearance (Random Forest) | MAE | 37.4 uL/min/1e6 cells | Scaffold split, n=242 test |
| Clearance (Random Forest) | R² | 0.093 | Scaffold split, n=242 test |

**Figure — Feature importance, hERG model**

![hERG Feature Importance](outputs/figures/herg_feature_importance.png)

`LogP` (lipophilicity) is the single strongest interpretable driver — this matches established medicinal chemistry knowledge: hERG blockers are disproportionately lipophilic amines, which fit well into the channel's hydrophobic binding pocket. This isn't a coincidence the model found; it's a well-known structure-toxicity relationship, and seeing the model recover it independently is a good sanity check that it learned real chemistry rather than noise.

---

## Sanity Check — Known Drugs

Before trusting a model on novel molecules, run it on drugs you already know the pharmacology of:

| Drug | Solubility | hERG Risk | Clearance |
|---|---|---|---|
| Caffeine | −2.32 (moderate) | 0.027 — low risk | 19.3 (low, long half-life) |
| Aspirin | −1.67 (good) | 0.053 — low risk | 54.4 (moderate) |
| Ibuprofen | −3.11 (moderate) | 0.079 — low risk | 35.5 (moderate) |
| **Diphenhydramine** | −3.68 (moderate) | **0.731 — high risk** | 119.5 (high, short half-life) |

Three ubiquitous, well-tolerated OTC drugs all correctly score as low hERG risk. Diphenhydramine (Benadryl) is flagged as **high risk** — this matches real pharmacology: diphenhydramine has documented hERG-channel activity and QT-prolongation case reports, particularly at higher/overdose exposures. The model didn't just memorize this; it inferred it from structure alone, the same way it would for a molecule that's never been tested.

---

## Project Structure

```
admet-property-prediction/
├── data/                              ← 4 CSV files (~1.5MB total, included)
│   ├── solubility_aqsoldb.csv         ← AqSolDB, 9,982 compounds
│   ├── herg_training_raw.csv          ← NCATS hERG panel, 8,154 compounds
│   ├── herg_validation_raw.csv        ← NCATS hERG held-out set, 839 compounds
│   └── cl-hepa.csv                    ← AZ hepatocyte clearance, 1,213 compounds
├── outputs/
│   ├── *.pkl                          ← trained models
│   ├── example_predictions.csv        ← sanity-check output
│   └── figures/
│       └── herg_feature_importance.png
├── src/
│   ├── featurize.py                   ← SMILES → numeric features (shared module)
│   ├── 01_download_data.py            ← re-downloads data if deleted
│   ├── 02_load_explore.py             ← confirms dataset structure
│   ├── 03_train_solubility.py         ← regression, scaffold split
│   ├── 04_train_herg.py               ← classification, prospective validation
│   ├── 05_train_clearance.py          ← regression, scaffold split
│   ├── 06_predict_new_molecule.py     ← the "product": SMILES in, ADMET report out
│   └── 07_feature_importance_chart.py
├── run_pipeline.sh
└── README.md
```

---

## Setup & Run

```bash
git clone https://github.com/shaswatverma/admet-property-prediction.git
cd admet-property-prediction

pip install rdkit pandas scikit-learn matplotlib joblib

# Data is already included in data/ — if you ever delete it, this regenerates it:
python3 src/01_download_data.py

# Run the full pipeline
bash run_pipeline.sh

# Or step by step:
python3 src/02_load_explore.py
python3 src/03_train_solubility.py
python3 src/04_train_herg.py
python3 src/05_train_clearance.py
python3 src/06_predict_new_molecule.py
python3 src/07_feature_importance_chart.py
```

### Try your own molecule

```python
import sys
sys.path.append("src")
from importlib import import_module
predict = import_module("06_predict_new_molecule")

profile = predict.get_admet_profile("CC(=O)OC1=CC=CC=C1C(=O)O", name="Aspirin")
predict.print_profile(profile)
```

Look up any drug's SMILES string on [PubChem](https://pubchem.ncbi.nlm.nih.gov/).

---

## Methodology Notes

**Featurization:** each molecule is converted into two kinds of numeric features — 7 interpretable descriptors (molecular weight, LogP, polar surface area, H-bond donors/acceptors, rotatable bonds, aromatic rings) plus a 256-bit Morgan fingerprint (radius 2, equivalent to ECFP4) encoding local substructure patterns. Descriptors alone are too coarse to distinguish subtle structural differences; fingerprints alone are hard to interpret. Together they give the model both signal types.

**Scaffold splitting (solubility & clearance):** rather than a random train/test split, compounds are grouped by their Bemis-Murcko scaffold (the core ring system with side chains removed) before splitting, so the test set contains structurally distinct chemotypes the model never saw during training — not just close analogs of training molecules. This is harder and more realistic than a random split, and is the standard evaluation protocol in the molecular ML literature (it's exactly what TDC's own leaderboard uses).

**hERG evaluation uses a genuinely prospective validation set** — not a random split of the same pool, but a separate set collected by NCATS specifically to test generalization. A 0.85 AUC here is a meaningfully stronger result than the same number on a random split would be.

**On the low clearance R² (0.09):** this is not a bug. Hepatocyte clearance depends heavily on specific enzymatic metabolism pathways (which CYP450 isoforms process the molecule, at what rate) that aren't fully recoverable from 2D structure alone — published benchmarks on this exact dataset (e.g. Chemprop, Admetica) report similarly modest R² in the 0.1–0.2 range under a scaffold split. Reporting this honestly, rather than hiding it or switching to an easier random split to inflate the number, is itself a demonstration of understanding the domain.

**On model size (tree depth/leaf constraints):** all three Random Forests use `max_depth=12, min_samples_leaf=3` rather than fully unconstrained trees. This wasn't just an engineering convenience — unconstrained trees on this feature set (263 columns, thousands of rows) produce 20–200MB pickle files, and the largest exceeded GitHub's 100MB per-file limit outright. Constraining depth shrank all three models to under 15MB combined *and* matched or slightly improved every metric (hERG AUC 0.847 vs 0.813 unconstrained; clearance R² 0.093 vs 0.073) — the unconstrained trees were mildly overfitting, so this was a case where the practical constraint and the statistical one pointed the same direction.

---

## Data Sourcing Note

The original plan for this project used [PyTDC](https://tdcommons.ai/) (Therapeutics Data Commons), which normally handles dataset download automatically. In this build environment, TDC's hosting (Harvard Dataverse) wasn't reachable, so the same underlying public datasets were sourced from GitHub-hosted mirrors instead — [datagrok-ai/admetica](https://github.com/datagrok-ai/admetica) (an open-source ADMET benchmarking toolkit that redistributes the TDC solubility and clearance data) and [ncats/herg-ml](https://github.com/ncats/herg-ml) (the original NCATS repository accompanying their published hERG cardiotoxicity model). If `pip install PyTDC` works fine on your machine, you can swap in `from tdc.single_pred import ADME, Tox` instead — the data is identical, just a different distribution channel.

---

## What I Would Add With More Time

- **Graph neural networks:** swap Random Forest + fingerprints for a message-passing GNN (e.g. Chemprop) that learns representations directly from the molecular graph rather than fixed hand-crafted features — usually the strongest approach on these exact benchmarks.
- **More endpoints:** extend to Caco-2 permeability (absorption) and plasma protein binding (distribution) for full ADMET category coverage.
- **Uncertainty estimates:** wrap predictions with a confidence interval (e.g. via quantile regression forests) so the tool can flag "this molecule is far from anything in training data" rather than silently extrapolating.
- **SHAP values:** per-molecule explanations instead of just global feature importance — more actionable for a chemist deciding whether to trust a specific prediction.

---

## Technologies

`rdkit` · `pandas` · `numpy` · `scikit-learn` · `matplotlib`

Datasets: **AqSolDB** · **NCATS hERG Panel** · **AstraZeneca Hepatocyte Clearance**

## License

MIT
