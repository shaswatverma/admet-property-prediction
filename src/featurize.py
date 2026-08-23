"""
featurize.py
------------
Shared featurization module used by every training script and the final
prediction tool. Converts a molecule's SMILES string into two kinds of
numeric features that a model can learn from:

  1. Descriptors  — 7 classic, human-interpretable drug-like properties
                     (molecular weight, LogP, polar surface area, etc.)
  2. Fingerprint   — a 256-bit Morgan fingerprint encoding which substructures
                     (functional groups, ring systems) are present in the molecule

Neither of these requires 3D structure — both are computed directly from the
2D graph encoded in the SMILES string.
"""

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem import rdFingerprintGenerator

# Public datasets always contain a small number of malformed/unusual SMILES
# (salts, mixtures, rare valence states). RDKit logs a warning for each one,
# which is expected and handled gracefully below (returns None -> zero-filled),
# so we silence the logger to keep training output readable.
RDLogger.DisableLog("rdApp.*")

# Reusable fingerprint generator (radius=2 is the standard "ECFP4"-equivalent radius)
_FP_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)


def compute_descriptors(smiles):
    """A handful of classic, interpretable drug-like properties.

    Returns None if the SMILES string can't be parsed (rare, but some
    public datasets contain a small number of malformed entries).
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {
        "MolWt": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HDonors": Descriptors.NumHDonors(mol),
        "HAcceptors": Descriptors.NumHAcceptors(mol),
        "RotatableBonds": Descriptors.NumRotatableBonds(mol),
        "AromaticRings": Descriptors.NumAromaticRings(mol),
    }


def compute_fingerprint(smiles, n_bits=256):
    """A Morgan (ECFP4-equivalent) fingerprint — encodes substructure
    patterns as a bit vector. Each bit represents whether a particular
    local substructure pattern is present in the molecule.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits, dtype=int)
    return _FP_GENERATOR.GetFingerprintAsNumPy(mol).astype(int)


def featurize_dataframe(df, smiles_col="Drug"):
    """Combine descriptors + fingerprint into one feature table.

    Rows where the SMILES string fails to parse get an all-zero descriptor
    row (rather than being dropped) so the output always has the same
    number of rows as the input — this matters for the training scripts,
    which need X and y to stay aligned.
    """
    desc_rows, fp_rows = [], []
    for smiles in df[smiles_col]:
        desc = compute_descriptors(smiles) or {}
        desc_rows.append(desc)
        fp_rows.append(compute_fingerprint(smiles))

    desc_df = pd.DataFrame(desc_rows)
    fp_df = pd.DataFrame(np.array(fp_rows), columns=[f"fp_{i}" for i in range(fp_rows[0].shape[0])])
    features = pd.concat([desc_df.reset_index(drop=True), fp_df.reset_index(drop=True)], axis=1)
    features = features.fillna(0)
    return features
