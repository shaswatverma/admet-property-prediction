"""
02_download_data.py
---------------------
Documents exactly how the three datasets were obtained, and re-downloads
them if you ever delete the data/ folder and want to reproduce it from
scratch.

NOTE ON DATA SOURCING: the original plan called for PyTDC (Therapeutics
Data Commons), which hosts these datasets on Harvard Dataverse. In some
network environments (e.g. sandboxed CI/build containers, some corporate
networks) that host isn't reachable — if `pip install PyTDC` and
`from tdc.single_pred import ADME` work fine on your machine, you can use
that instead and skip this script entirely; the data is identical.

The URLs below are GitHub-hosted mirrors of the exact same underlying
public datasets:
  - Solubility  → same AqSolDB data TDC serves (via datagrok-ai/admetica,
                  an open-source ADMET benchmarking project)
  - hERG        → the original NCATS/FDA cardiotoxicity panel (published
                  alongside the peer-reviewed NCATS hERG ML study)
  - Clearance   → the same AstraZeneca hepatocyte clearance data TDC serves
"""

import os
import urllib.request

DATA = "data"
os.makedirs(DATA, exist_ok=True)

FILES = {
    "solubility_aqsoldb.csv":
        "https://raw.githubusercontent.com/datagrok-ai/admetica/main/ADMET/absorption/solubility/solubility.csv",
    "cl-hepa.csv":
        "https://raw.githubusercontent.com/datagrok-ai/admetica/main/ADMET/excretion/cl-hepa/cl-hepa.csv",
    "herg_training_raw.csv":
        "https://raw.githubusercontent.com/ncats/herg-ml/master/data/train_valid/training_set.csv",
    "herg_validation_raw.csv":
        "https://raw.githubusercontent.com/ncats/herg-ml/master/data/train_valid/validation_set.csv",
}

for filename, url in FILES.items():
    dest = os.path.join(DATA, filename)
    if os.path.exists(dest):
        print(f"✓ {filename} already present, skipping")
        continue
    print(f"Downloading {filename}...")
    urllib.request.urlretrieve(url, dest)
    print(f"  ✓ saved to {dest}")

print("\n✓ All datasets ready. Proceed to 01_load_explore.py")
