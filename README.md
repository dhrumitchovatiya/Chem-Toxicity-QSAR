# Chem Toxicity QSAR

## Project Overview

This project builds a QSAR (Quantitative Structure-Activity Relationship) model to predict **SR-p53 toxicity** using molecular descriptors derived from chemical structures.

The objective is to classify molecules as:

- Toxic (1)
- Non-Toxic (0)

using machine learning and chemistry-informed feature engineering.

---

## Dataset

- Dataset: Tox21
- Total molecules after cleaning: 6695
- Positive (toxic): 423
- Negative (non-toxic): 6272

Target endpoint:
- SR-p53

---

## Tools & Libraries

- Python
- Pandas
- NumPy
- RDKit
- Scikit-Learn
- XGBoost

---

## Feature Engineering

The model uses **49 chemistry-based descriptors**.

### Core molecular descriptors
- Molecular Weight (MolWt)
- Heavy Atom Molecular Weight
- LogP
- TPSA
- Hydrogen Bond Donors
- Hydrogen Bond Acceptors
- Rotatable Bonds
- Ring Count

### Structural descriptors
- BertzCT
- BalabanJ
- Kappa2
- Kappa3
- Ipc
- Partial Charges

### Functional groups
- Nitro
- Nitroso
- Aldehyde
- Phenol
- Sulfonamide
- Isothiocyanate
- Amide
- Ester
- Carboxylic Acid
- Ketone
- Lactone
- Epoxide
- Benzene
- Ether

### Custom engineered toxicity features
Additional domain-inspired features were created to improve toxicity detection:

- Carbonyl Burden
- Nitrogen Count
- Oxygen Count
- Nitrogen Ratio
- Oxygen Ratio
- Halogen Count
- F / Cl / Br / I counts

---

## Model Training

Models explored during experimentation:

- Random Forest (baseline)
- XGBoost (final model)
- Morgan Fingerprint hybrid model
- Multiple threshold tuning experiments

Final selected model:

**XGBoost with threshold = 0.30**

---

## Final Model Performance

Evaluation metrics for the final XGBoost model:

| Metric | Score |
|--------|------:|
| Precision | 0.2315 |
| Recall | 0.6173 |
| F1 Score | 0.3367 |
| ROC AUC | 0.8317 |

Confusion Matrix:

| | Predicted Non-Toxic | Predicted Toxic |
|---|---:|---:|
| Actual Non-Toxic | 1092 | 166 |
| Actual Toxic | 31 | 50 |

### Why Recall Was Prioritized

In toxicity prediction, **False Negatives are dangerous**.

A false negative means:

> A toxic molecule is predicted as non-toxic.

This can cause harmful compounds to pass screening.

Therefore, recall was prioritized over overall accuracy.

---

## Error Analysis & Investigation

A major focus of this project was understanding **why the model fails**.

The following experiments were performed:

### False Negative Analysis
Compared:

- True Positives (TP)
- False Negatives (FN)
- False Positives (FP)
- True Negatives (TN)

Key finding:

False negatives were generally:

- Larger molecules
- More polar molecules
- Richer in oxygen atoms
- Richer in nitrogen atoms
- Higher carbonyl burden

### Additional Experiments Performed

- Threshold optimization (0.20 / 0.25 / 0.30)
- QED drug-likeness analysis
- Functional group comparison
- Morgan fingerprint integration
- SHAP-based feature importance
- Descriptor ablation experiments

---

## Key Findings

1. XGBoost outperformed Random Forest for SR-p53 toxicity classification.

2. Lower thresholds improved recall but created excessive false positives.

3. False negatives were enriched in chemically complex, polar molecules.

4. Morgan fingerprints did not improve recall.

5. Additional descriptor engineering produced only small improvements.

---

## Final Conclusion

This project shows that descriptor-based QSAR models can capture significant toxicity-related chemical patterns, but SR-p53 toxicity remains challenging due to biological complexity and class imbalance.

The investigation suggests that the remaining false negatives are caused less by missing descriptors and more by complex biological mechanisms not fully captured by traditional molecular descriptors.

---

## Future Work

Potential improvements:

- Graph Neural Networks (DeepChem)
- Protein-ligand interaction features
- Ensemble models
- Larger toxicity datasets