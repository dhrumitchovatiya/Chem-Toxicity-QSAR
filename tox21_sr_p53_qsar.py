import pandas as pd
import numpy as np

from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

from xgboost import XGBClassifier

# ======================================
# SUPPRESS WARNINGS
# ======================================

RDLogger.DisableLog('rdApp.*')

# ======================================
# LOAD DATA
# ======================================

df = pd.read_csv("tox21.csv")

print("Original Shape:", df.shape)

df = df.drop_duplicates(subset=["smiles"])
df = df.dropna(subset=["smiles"])

print("After Cleaning:", df.shape)

# ======================================
# TARGET
# ======================================

target = "SR-p53"

df = df.dropna(subset=[target])

print("\nTarget Distribution:")
print(df[target].value_counts())

# ======================================
# DESCRIPTORS
# ======================================

descriptor_names = [
    name for name, func
    in Descriptors.descList
]

def calculate_descriptors(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    values = []

    for name, func in Descriptors.descList:

        try:
            values.append(func(mol))

        except:
            values.append(np.nan)

    return values

descriptor_data = []
targets = []
smiles_list = []

invalid_count = 0

for _, row in df.iterrows():

    desc = calculate_descriptors(
        row["smiles"]
    )

    if desc is not None:

        descriptor_data.append(desc)

        targets.append(row[target])

        smiles_list.append(
            row["smiles"]
        )

    else:

        invalid_count += 1

print("\nInvalid Molecules:", invalid_count)

X_full = pd.DataFrame(
    descriptor_data,
    columns=descriptor_names
)

y = pd.Series(targets)

# ======================================
# REMOVE MOLECULES WITH BAD CHARGES
# ======================================

charge_cols = [
    "MaxPartialCharge",
    "MinPartialCharge",
    "MaxAbsPartialCharge",
    "MinAbsPartialCharge"
]

charge_bad_mask = pd.Series(
    False,
    index=X_full.index
)

for col in charge_cols:

    charge_bad_mask |= (
        X_full[col].isna()
    )

    charge_bad_mask |= (
        np.isinf(X_full[col])
    )

print(
    "\nBad Charge Molecules:"
)

print(
    charge_bad_mask.sum()
)

# Remove bad molecules

X_full = X_full.loc[
    ~charge_bad_mask
].reset_index(drop=True)

y = y.loc[
    ~charge_bad_mask
].reset_index(drop=True)

smiles_list = list(
    pd.Series(smiles_list).loc[
        ~charge_bad_mask
    ]
)

print(
    "\nShape After Charge Filtering:"
)

print(X_full.shape)

# ======================================
# CLEAN REMAINING DESCRIPTORS
# ======================================

X_full = X_full.replace(
    [np.inf, -np.inf],
    np.nan
)

bad_cols = []

for col in X_full.columns:

    if col in charge_cols:
        continue

    if X_full[col].isna().any():

        bad_cols.append(col)

print(
    "\nOther Problematic Descriptors:"
)

print(bad_cols)

X_full = X_full.drop(
    columns=bad_cols
)

# ======================================
# LOG IPC
# ======================================

if "Ipc" in X_full.columns:

    X_full["Ipc"] = np.log1p(
        X_full["Ipc"]
    )

    X_full["Ipc"] = X_full["Ipc"].fillna(
        X_full["Ipc"].median()
    )

# ======================================
# HALOGEN COUNTER
# ======================================

def count_atoms(smiles, symbol):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return 0

    return sum(
        1
        for atom in mol.GetAtoms()
        if atom.GetSymbol() == symbol
    )

# ======================================
# CHEMISTRY-INFORMED QSAR V2
# ======================================

X = pd.DataFrame()

# --------------------------------------
# PHYSICOCHEMICAL
# --------------------------------------

X["MolWt"] = X_full["MolWt"]

X["HeavyAtomMolWt"] = X_full["HeavyAtomMolWt"]

X["MolLogP"] = X_full["MolLogP"]

X["TPSA"] = X_full["TPSA"]

X["NumHDonors"] = X_full["NumHDonors"]

X["NumHAcceptors"] = X_full["NumHAcceptors"]

X["NumRotatableBonds"] = X_full["NumRotatableBonds"]

X["RingCount"] = X_full["RingCount"]

# --------------------------------------
# TOPOLOGY
# --------------------------------------

X["BertzCT"] = X_full["BertzCT"]

X["BalabanJ"] = X_full["BalabanJ"]

X["Kappa2"] = X_full["Kappa2"]

X["Kappa3"] = X_full["Kappa3"]

X["Ipc"] = X_full["Ipc"]

# --------------------------------------
# CHARGE DESCRIPTORS
# --------------------------------------

X["MaxPartialCharge"] = X_full["MaxPartialCharge"]

X["MinPartialCharge"] = X_full["MinPartialCharge"]

X["MaxAbsPartialCharge"] = X_full["MaxAbsPartialCharge"]

X["MinAbsPartialCharge"] = X_full["MinAbsPartialCharge"]

# --------------------------------------
# CHARGE DESCRIPTORS
# --------------------------------------

charge_cols = [
    "MaxPartialCharge",
    "MinPartialCharge",
    "MaxAbsPartialCharge",
    "MinAbsPartialCharge"
]

# ======================================
# TOXICOPHORES
# ======================================

X["fr_nitro"] = X_full["fr_nitro"]

X["fr_nitroso"] = X_full["fr_nitroso"]

X["fr_aldehyde"] = X_full["fr_aldehyde"]

X["fr_phenol"] = X_full["fr_phenol"]

X["fr_sulfonamd"] = X_full["fr_sulfonamd"]

X["fr_isothiocyan"] = X_full["fr_isothiocyan"]

X["fr_N_O"] = X_full["fr_N_O"]

# ======================================
# FALSE NEGATIVE CHEMISTRY
# ======================================

X["fr_benzene"] = X_full["fr_benzene"]

X["fr_ether"] = X_full["fr_ether"]

X["fr_NH0"] = X_full["fr_NH0"]

X["fr_NH1"] = X_full["fr_NH1"]

X["fr_NH2"] = X_full["fr_NH2"]

X["fr_amide"] = X_full["fr_amide"]

X["fr_COO"] = X_full["fr_COO"]

X["fr_ester"] = X_full["fr_ester"]

X["HeavyAtomCount"] = X_full["HeavyAtomCount"]

X["NumHeteroatoms"] = X_full["NumHeteroatoms"]

X["FractionCSP3"] = X_full["FractionCSP3"]

# ======================================
# CARBONYL CHEMISTRY
# ======================================

X["fr_ketone"] = X_full["fr_ketone"]

X["fr_imide"] = X_full["fr_imide"]

X["fr_lactone"] = X_full["fr_lactone"]

X["fr_epoxide"] = X_full["fr_epoxide"]

# ======================================
# CARBONYL BURDEN
# ======================================

X["Carbonyl_Burden"] = (

    X["fr_amide"]

    + X["fr_ester"]

    + X["fr_ketone"]

    + X["fr_lactone"]

    + X["fr_imide"]

    + X["fr_COO"]

)

# ======================================
# NITROGEN / OXYGEN COUNTS
# ======================================

n_count = []
o_count = []

for smiles in smiles_list:

    mol = Chem.MolFromSmiles(smiles)

    n = 0
    o = 0

    for atom in mol.GetAtoms():

        if atom.GetSymbol() == "N":
            n += 1

        elif atom.GetSymbol() == "O":
            o += 1

    n_count.append(n)
    o_count.append(o)

X["Nitrogen_Count"] = n_count

X["Oxygen_Count"] = o_count

X["Nitrogen_Ratio"] = (
    X["Nitrogen_Count"] /
    X["HeavyAtomCount"]
)

X["Oxygen_Ratio"] = (
    X["Oxygen_Count"] /
    X["HeavyAtomCount"]
)

# --------------------------------------
# HALOGENS
# --------------------------------------

f_count = []
cl_count = []
br_count = []
i_count = []
halogen_count = []

for smiles in smiles_list:

    mol = Chem.MolFromSmiles(smiles)

    f = 0
    cl = 0
    br = 0
    i = 0

    for atom in mol.GetAtoms():

        symbol = atom.GetSymbol()

        if symbol == "F":
            f += 1

        elif symbol == "Cl":
            cl += 1

        elif symbol == "Br":
            br += 1

        elif symbol == "I":
            i += 1

    f_count.append(f)

    cl_count.append(cl)

    br_count.append(br)

    i_count.append(i)

    halogen_count.append(
        f + cl + br + i
    )

X["F_Count"] = f_count

X["Cl_Count"] = cl_count

X["Br_Count"] = br_count

X["I_Count"] = i_count

X["Halogen_Count"] = halogen_count

print("\nQSAR V2 Feature Shape:")

print(X.shape)

print("\nFeatures Used:")

print(list(X.columns))

print("\nQSAR V4 Feature Shape:")

print(
    X.shape
)

X = X.drop(
    columns=[
        "BertzCT",
        "HeavyAtomMolWt",
        "MolLogP",
        "FractionCSP3"
    ],
    errors="ignore"
)

# ======================================
# TRAIN TEST SPLIT
# ======================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

negative = (y_train == 0).sum()
positive = (y_train == 1).sum()

scale_pos_weight = (
    negative / positive
)

print("\nScale Pos Weight:")
print(scale_pos_weight)

# ======================================
# XGBOOST
# ======================================

xgb = XGBClassifier(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric="logloss"
)

xgb.fit(
    X_train,
    y_train
)

# ======================================
# PREDICTIONS
# ======================================

proba = xgb.predict_proba(
    X_test
)[:, 1]

# ======================================
# THRESHOLD TEST
# ======================================

thresholds = [
    0.30,
]


for threshold in thresholds:

    pred = (
        proba >= threshold
    ).astype(int)

    print("\n")
    print("=" * 60)
    print(
        f"THRESHOLD = {threshold}"
    )
    print("=" * 60)

    print(
        "Precision:",
        round(
            precision_score(
                y_test,
                pred
            ),
            4
        )
    )

    print(
        "Recall:",
        round(
            recall_score(
                y_test,
                pred
            ),
            4
        )
    )

    print(
        "F1:",
        round(
            f1_score(
                y_test,
                pred
            ),
            4
        )
    )

    print(
        confusion_matrix(
            y_test,
            pred
        )
    )

print("\nROC AUC:")
print(
    roc_auc_score(
        y_test,
        proba
    )
)

# ======================================
# SAVE TP TN FP FN
# ======================================

test_smiles = (
    pd.Series(smiles_list)
    .iloc[X_test.index]
    .reset_index(drop=True)
)

results = X_test.copy()

results["SMILES"] = test_smiles.values

results["Actual"] = y_test.values

results["Prediction"] = pred

results["Probability"] = proba

# --------------------------------------
# TRUE POSITIVE
# --------------------------------------

tp = results[
    (results["Actual"] == 1) &
    (results["Prediction"] == 1)
].copy()

tp.to_csv(
    "TP.csv",
    index=False
)

# --------------------------------------
# FALSE NEGATIVE
# --------------------------------------

fn = results[
    (results["Actual"] == 1) &
    (results["Prediction"] == 0)
].copy()

fn.to_csv(
    "FN.csv",
    index=False
)

# --------------------------------------
# FALSE POSITIVE
# --------------------------------------

fp = results[
    (results["Actual"] == 0) &
    (results["Prediction"] == 1)
].copy()

fp.to_csv(
    "FP.csv",
    index=False
)

# --------------------------------------
# TRUE NEGATIVE
# --------------------------------------

tn = results[
    (results["Actual"] == 0) &
    (results["Prediction"] == 0)
].copy()

tn.to_csv(
    "TN.csv",
    index=False
)

# ======================================
# SUMMARY
# ======================================

print("\n")
print("="*60)
print("CONFUSION GROUPS")
print("="*60)

print("TP:", len(tp))
print("FN:", len(fn))
print("FP:", len(fp))
print("TN:", len(tn))

print("\nSaved:")
print("TP.csv")
print("FN.csv")
print("FP.csv")
print("TN.csv")