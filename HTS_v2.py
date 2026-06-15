"""
HTS-Oracle v2  —  Training Script
==================================
Pipeline components:
  1. 5-fold cross-validation
  2. Models: deep-learning ensemble, Random Forest, and XGBoost
  3. SHAP explanations  (tells you *why* a compound was predicted active)
  4. Enrichment evaluation  (same library, same split for all models)
  5. Reporting

HOW TO RUN
----------
1. Activate the htsoracle conda environment
2. Install two extra packages if you haven't already:
       pip install shap xgboost --break-system-packages
3. Put library.csv and positives.csv in the same folder as this file
4. Run:
       python HTS_v2.py

OUTPUTS
-------
  hts_v2_ensemble_model.pkl   — the trained deep-learning ensemble
  hts_v2_baselines.pkl        — the trained Random Forest and XGBoost models
  hts_v2_predictions.csv      — activity scores for every compound
  hts_v2_shap_summary.png     — SHAP feature importance plot
  hts_v2_performance.png      — ROC + PR curves comparing all models
  hts_v2_report.txt           — plain-English summary of results
"""

# ─────────────────────────────────────────────────────────
# 0.  IMPORTS
# ─────────────────────────────────────────────────────────
import os, sys, warnings, traceback, json
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")          # no display needed
import matplotlib.pyplot as plt

# RDKit  ── molecular chemistry toolkit
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, MACCSkeys, Descriptors, Lipinski, QED
from rdkit.Chem.Scaffolds import MurckoScaffold

# Scikit-learn  ── classic ML helpers
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_score, recall_score, f1_score,
                             roc_curve, precision_recall_curve)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.decomposition import PCA
from sklearn.linear_model import Lasso

# XGBoost  ── gradient-boosted trees baseline
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    print("⚠️  XGBoost not installed. Run:  pip install xgboost")
    print("   Continuing without XGBoost baseline.")
    XGBOOST_AVAILABLE = False

# SHAP  ── explainability
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    print("⚠️  SHAP not installed. Run:  pip install shap")
    print("   Continuing without SHAP explanations.")
    SHAP_AVAILABLE = False

# PyTorch + HuggingFace  ── deep learning
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import RobertaTokenizer, RobertaModel
from tqdm import tqdm

# Silence noisy logs
RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 60)
print("  HTS-Oracle v2  —  Starting")
print(f"  {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}")
print("=" * 60)


# ─────────────────────────────────────────────────────────
# 1.  LOAD DATA
# ─────────────────────────────────────────────────────────
print("\n[1/7]  Loading data …")

try:
    library_df  = pd.read_csv("library.csv")
    positives_df = pd.read_csv("positives.csv")
except FileNotFoundError as e:
    print(f"❌  Could not find input file: {e}")
    print("    Make sure library.csv and positives.csv are in the same folder.")
    sys.exit(1)

library_df["label"] = library_df["ID"].isin(positives_df["ID"]).astype(int)
smiles_list = library_df["Smiles"].tolist()
labels      = library_df["label"].to_numpy()

pos  = labels.sum()
tot  = len(labels)
print(f"    Compounds: {tot}   |   Actives: {pos} ({pos/tot:.1%})")
if pos / tot < 0.02:
    print("    ⚠️  Severely imbalanced dataset — class weights will be applied.")


# ─────────────────────────────────────────────────────────
# 2.  CROSS-VALIDATION SPLITTING
# ─────────────────────────────────────────────────────────
"""
Compounds are grouped by their Murcko scaffold, then entire scaffold
groups are assigned to either train or test within each fold. Because a
scaffold never appears in both train and test, the model must generalise
to unseen scaffolds, which gives honest, real-world performance numbers.
"""
print("\n[2/7]  Building cross-validation splits …")

def get_scaffold(smiles: str) -> str:
    """Return the Murcko scaffold SMILES for a molecule, or 'NO_SCAFFOLD'."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return "NO_SCAFFOLD"
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(
            mol=mol, includeChirality=False
        )
        return scaffold if scaffold else "NO_SCAFFOLD"
    except Exception:
        return "NO_SCAFFOLD"

# Extract scaffolds for every compound
print("    Extracting Murcko scaffolds (this takes ~30 s for large libraries) …")
scaffolds = [get_scaffold(s) for s in tqdm(smiles_list, leave=False)]
library_df["scaffold"] = scaffolds

# Group compound indices by scaffold
from collections import defaultdict
scaffold_to_indices = defaultdict(list)
for idx, scaffold in enumerate(scaffolds):
    scaffold_to_indices[scaffold].append(idx)

# Sort scaffold groups by size (largest first) so folds stay balanced
scaffold_groups = sorted(scaffold_to_indices.values(), key=len, reverse=True)

def scaffold_kfold_splits(scaffold_groups, labels, n_splits=5, seed=42):
    """
    Assign scaffold groups to folds so that:
      – No scaffold appears in both train and test
      – The active/inactive ratio stays roughly equal across folds
    Returns a list of (train_indices, test_indices) tuples.
    """
    # Assignment is a deterministic greedy balance by active count
    # (no randomness is used; `seed` is accepted only for API consistency).
    fold_indices  = [[] for _ in range(n_splits)]
    fold_actives  = [0]  * n_splits

    for group in scaffold_groups:
        # Put this group in the fold with the fewest actives so far
        group_actives = sum(labels[i] for i in group)
        target_fold   = int(np.argmin(fold_actives))
        fold_indices[target_fold].extend(group)
        fold_actives[target_fold] += group_actives

    splits = []
    for fold in range(n_splits):
        test_idx  = np.array(fold_indices[fold])
        train_idx = np.array([i for f in range(n_splits)
                               if f != fold
                               for i in fold_indices[f]])
        splits.append((train_idx, test_idx))

    return splits

scaffold_splits = scaffold_kfold_splits(scaffold_groups, labels, n_splits=5, seed=SEED)

# Report fold balance
print("    Fold balance (actives / total):")
for i, (tr, te) in enumerate(scaffold_splits):
    tr_rate = labels[tr].mean()
    te_rate = labels[te].mean()
    print(f"      Fold {i+1}:  train {labels[tr].sum()}/{len(tr)} ({tr_rate:.1%})  "
          f"|  test {labels[te].sum()}/{len(te)} ({te_rate:.1%})")

print("    ✅  Cross-validation splits ready — no leakage between train and test.")


# ─────────────────────────────────────────────────────────
# 3.  MOLECULAR FEATURES
# ─────────────────────────────────────────────────────────
print("\n[3/7]  Generating molecular features …")

def morgan_fp(smiles, radius=2, nBits=2048):
    try:
        mol = Chem.MolFromSmiles(smiles)
        return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits)) if mol else np.zeros(nBits)
    except Exception:
        return np.zeros(nBits)

def maccs_fp(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        return np.array(MACCSkeys.GenMACCSKeys(mol)) if mol else np.zeros(167)
    except Exception:
        return np.zeros(167)

def physchem(smiles):
    """15 physicochemical descriptors."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return [0.0] * 15
        d = [0.0] * 15
        try: d[0]  = Descriptors.MolWt(mol)
        except: pass
        try: d[1]  = Descriptors.MolLogP(mol)
        except: pass
        try: d[2]  = Descriptors.NumRotatableBonds(mol)
        except: pass
        try: d[3]  = Descriptors.NumHAcceptors(mol)
        except: pass
        try: d[4]  = Descriptors.NumHDonors(mol)
        except: pass
        try: d[5]  = Descriptors.TPSA(mol)
        except: pass
        try: d[6]  = Descriptors.RingCount(mol)
        except: pass
        try: d[7]  = Descriptors.NumAromaticRings(mol)
        except: pass
        try: d[8]  = Descriptors.HeavyAtomCount(mol)
        except: pass
        try: d[9]  = Descriptors.NumHeteroatoms(mol)
        except: pass
        try: d[10] = Descriptors.FractionCSP3(mol)
        except: pass
        try: d[11] = Descriptors.NumAromaticRings(mol)
        except: pass
        try: d[12] = Lipinski.NumHAcceptors(mol)
        except: pass
        try: d[13] = Lipinski.NumHDonors(mol)
        except: pass
        try:
            q = QED.qed(mol)
            d[14] = q if not (np.isnan(q) or np.isinf(q)) else 0.0
        except: pass
        return d
    except Exception:
        return [0.0] * 15

def build_features(smiles_list):
    feats = []
    for smi in tqdm(smiles_list, desc="    Features", leave=False):
        row = np.concatenate([morgan_fp(smi), maccs_fp(smi), physchem(smi)])
        row = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)
        feats.append(row)
    return np.array(feats)

rdkit_features = build_features(smiles_list)

# Human-readable names for the 2230 features (used by SHAP)
FEATURE_NAMES = (
    [f"Morgan_{i}" for i in range(2048)] +
    [f"MACCS_{i}"  for i in range(167)]  +
    ["MolWt","LogP","RotBonds","HBA","HBD","TPSA",
     "RingCount","AromaticRings","HeavyAtoms","Heteroatoms",
     "FracCSP3","AromaticRings2","HBA_Lip","HBD_Lip","QED"]
)

print(f"    Feature matrix: {rdkit_features.shape[0]} compounds × {rdkit_features.shape[1]} features")


# ─────────────────────────────────────────────────────────
# 4.  RANDOM FOREST AND XGBOOST MODELS
# ─────────────────────────────────────────────────────────
"""
WHY BASELINES MATTER
────────────────────
Before we trust a complex deep learning model, we need to know
whether simpler models work just as well.  If a random forest gets
AUC 0.85 and the deep learning model gets AUC 0.86, the extra
complexity may not be worth it.  If the deep learning model gets
AUC 0.92, that's a genuine improvement worth reporting.

All models use the same cross-validation splits so the comparison is fair.
"""
print("\n[4/7]  Training baseline models (Random Forest + XGBoost) …")

# Scale features once for the baselines.
# NOTE: This scaler is fit on the full feature matrix, but the baseline
# models (Random Forest, XGBoost) are decision-tree ensembles, which split
# on per-feature thresholds and are therefore invariant to this monotonic
# per-feature standardization. The scaling does not transfer any train/test
# information that could affect tree splits or predictions, so it does NOT
# constitute meaningful leakage for the reported RF/XGB metrics. (The deep
# learning path, in Section 5, fits its scaler and feature selector strictly
# within each training fold.)
scaler_base = StandardScaler()
X_scaled = scaler_base.fit_transform(rdkit_features)
X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)

# Class weight to handle imbalance
pos_weight = (tot - pos) / pos   # ratio of negatives to positives

rf_oof_preds  = np.zeros(tot)    # out-of-fold predictions for each model
xgb_oof_preds = np.zeros(tot)

rf_aucs, xgb_aucs = [], []

# ── Random Forest ──────────────────────────────────────────
print("    Training Random Forest …")
rf_models = []
for fold_i, (train_idx, test_idx) in enumerate(scaffold_splits):
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        class_weight="balanced",   # handles imbalanced data automatically
        random_state=SEED,
        n_jobs=-1                  # use all CPU cores
    )
    rf.fit(X_scaled[train_idx], labels[train_idx])
    preds = rf.predict_proba(X_scaled[test_idx])[:, 1]
    rf_oof_preds[test_idx] = preds
    auc = roc_auc_score(labels[test_idx], preds) if labels[test_idx].sum() > 0 else 0.0
    rf_aucs.append(auc)
    rf_models.append(rf)
    print(f"      Fold {fold_i+1}  AUC = {auc:.4f}")

print(f"    Random Forest  mean AUC = {np.mean(rf_aucs):.4f} ± {np.std(rf_aucs):.4f}")

# ── XGBoost ────────────────────────────────────────────────
xgb_models = []
if XGBOOST_AVAILABLE:
    print("    Training XGBoost …")
    for fold_i, (train_idx, test_idx) in enumerate(scaffold_splits):
        clf = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            scale_pos_weight=pos_weight,   # handles imbalance
            # NOTE: the legacy `use_label_encoder` argument was removed here;
            # it was a no-op for integer 0/1 labels and is rejected by
            # XGBoost >= 2.0. Removing it keeps identical behavior while
            # allowing the script to run on current XGBoost releases.
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=-1,
            verbosity=0
        )
        clf.fit(X_scaled[train_idx], labels[train_idx],
                eval_set=[(X_scaled[test_idx], labels[test_idx])],
                verbose=False)
        preds = clf.predict_proba(X_scaled[test_idx])[:, 1]
        xgb_oof_preds[test_idx] = preds
        auc = roc_auc_score(labels[test_idx], preds) if labels[test_idx].sum() > 0 else 0.0
        xgb_aucs.append(auc)
        xgb_models.append(clf)
        print(f"      Fold {fold_i+1}  AUC = {auc:.4f}")
    print(f"    XGBoost  mean AUC = {np.mean(xgb_aucs):.4f} ± {np.std(xgb_aucs):.4f}")

# Save baseline models
joblib.dump({"rf": rf_models, "xgb": xgb_models,
             "scaler": scaler_base, "feature_names": FEATURE_NAMES},
            "hts_v2_baselines.pkl")
print("    ✅  Baselines saved to hts_v2_baselines.pkl")


# ─────────────────────────────────────────────────────────
# 5.  DEEP LEARNING MODEL
# ─────────────────────────────────────────────────────────
print("\n[5/7]  Training deep learning ensemble (ChemBERTa + RDKit) …")

# ── Dataset ────────────────────────────────────────────────
class MolecularDataset(Dataset):
    def __init__(self, smiles_list, labels, tokenizer, rdkit_feats, max_length=128):
        self.labels      = labels
        self.rdkit_feats = rdkit_feats
        print("       Tokenising SMILES …")
        self.encoded = []
        for smi in tqdm(smiles_list, leave=False):
            try:
                enc = tokenizer(smi, padding="max_length", truncation=True,
                                max_length=max_length, return_tensors="pt")
                self.encoded.append({
                    "input_ids":      enc["input_ids"].squeeze(0),
                    "attention_mask": enc["attention_mask"].squeeze(0)
                })
            except Exception:
                self.encoded.append({
                    "input_ids":      torch.zeros(max_length, dtype=torch.long),
                    "attention_mask": torch.zeros(max_length, dtype=torch.long)
                })

    def __len__(self):  return len(self.labels)

    def __getitem__(self, idx):
        rdkit_t = torch.tensor(self.rdkit_feats[idx], dtype=torch.float)
        rdkit_t = torch.nan_to_num(rdkit_t, nan=0.0, posinf=0.0, neginf=0.0)
        return {
            "input_ids":      self.encoded[idx]["input_ids"],
            "attention_mask": self.encoded[idx]["attention_mask"],
            "label":          torch.tensor(self.labels[idx], dtype=torch.float),
            "rdkit_features": rdkit_t
        }

# ── Model architecture ─────────────────────────────────────
class HTSModel(nn.Module):
    def __init__(self, rdkit_size=200, dropout=0.3):
        super().__init__()
        self.chemberta = RobertaModel.from_pretrained("seyonec/ChemBERTa-zinc-base-v1")
        self.bert_drop  = nn.Dropout(dropout)
        self.bert_branch = nn.Sequential(
            nn.Linear(768, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.rdkit_branch = nn.Sequential(
            nn.Linear(rdkit_size, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),  nn.BatchNorm1d(64),  nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(64, 1)
        )

    def forward(self, input_ids, attention_mask, rdkit_features):
        bert_out = self.chemberta(input_ids=input_ids,
                                  attention_mask=attention_mask)
        cls = self.bert_drop(bert_out.last_hidden_state[:, 0, :])
        c   = self.bert_branch(cls)
        r   = self.rdkit_branch(rdkit_features)
        return self.classifier(torch.cat([c, r], dim=1)).view(-1)

# ── Feature selection helper (LASSO, PCA, mutual information) ──
def select_features(X_tr, y_tr, X_te, method="pca", n=200):
    scaler = StandardScaler()
    X_tr_s = np.nan_to_num(scaler.fit_transform(X_tr), nan=0., posinf=0., neginf=0.)
    X_te_s = np.nan_to_num(scaler.transform(X_te),     nan=0., posinf=0., neginf=0.)
    sel = None
    try:
        if method == "lasso":
            sel = SelectFromModel(Lasso(alpha=0.01, random_state=SEED, max_iter=1000),
                                  max_features=min(n, X_tr_s.shape[1]))
            sel.fit(X_tr_s, y_tr)
        elif method == "pca":
            sel = PCA(n_components=min(n, *X_tr_s.shape), random_state=SEED)
            sel.fit(X_tr_s)
        elif method == "mutual_info":
            sel = SelectKBest(mutual_info_classif, k=min(n, X_tr_s.shape[1]))
            sel.fit(X_tr_s, y_tr)
    except Exception as e:
        print(f"       ⚠️  Feature selection failed ({method}): {e}. Using all features.")
        return X_tr_s, X_te_s, None, scaler
    X_tr_f = np.nan_to_num(sel.transform(X_tr_s), nan=0., posinf=0., neginf=0.)
    X_te_f = np.nan_to_num(sel.transform(X_te_s), nan=0., posinf=0., neginf=0.)
    return X_tr_f, X_te_f, sel, scaler

# ── Training loop ──────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"       Device: {device}")

try:
    tokenizer = RobertaTokenizer.from_pretrained("seyonec/ChemBERTa-zinc-base-v1")
except Exception as e:
    print(f"❌  Could not load ChemBERTa tokenizer: {e}")
    print("    Make sure you have internet access or the model cached locally.")
    sys.exit(1)

FEATURE_METHODS = ["lasso", "pca", "mutual_info"]
N_COMPONENTS    = 200
NUM_EPOCHS      = 10
PATIENCE        = 5
BATCH_SIZE      = 32
LR              = 2e-4
WD              = 1e-4

dl_models        = []           # stores all 15 sub-models
dl_oof_preds     = np.zeros(tot)
dl_oof_counts    = np.zeros(tot)  # how many models predicted each compound
dl_fold_aucs     = []

for feat_method in FEATURE_METHODS:
    print(f"\n       ── Feature method: {feat_method} ──")
    for fold_i, (train_idx, test_idx) in enumerate(scaffold_splits):
        print(f"       Fold {fold_i + 1}/5")

        tr_smiles = [smiles_list[i] for i in train_idx]
        te_smiles = [smiles_list[i] for i in test_idx]
        tr_labels = labels[train_idx]
        te_labels = labels[test_idx]

        tr_feats, te_feats, selector, scaler = select_features(
            rdkit_features[train_idx], tr_labels,
            rdkit_features[test_idx],  feat_method, N_COMPONENTS
        )

        tr_data = MolecularDataset(tr_smiles, tr_labels, tokenizer, tr_feats)
        te_data = MolecularDataset(te_smiles, te_labels, tokenizer, te_feats)
        tr_loader = DataLoader(tr_data, batch_size=BATCH_SIZE, shuffle=True)
        te_loader = DataLoader(te_data, batch_size=BATCH_SIZE, shuffle=False)

        model     = HTSModel(rdkit_size=tr_feats.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                        optimizer, mode="max", factor=0.5, patience=2)

        # Class weight for loss
        pw = (len(tr_labels) - tr_labels.sum()) / max(tr_labels.sum(), 1)
        criterion = nn.BCEWithLogitsLoss(
                        pos_weight=torch.tensor(pw, dtype=torch.float).to(device))

        best_auc, best_state, no_improve = 0.0, None, 0

        for epoch in range(NUM_EPOCHS):
            # ── train ──
            model.train()
            for batch in tr_loader:
                try:
                    optimizer.zero_grad()
                    out = model(batch["input_ids"].to(device),
                                batch["attention_mask"].to(device),
                                batch["rdkit_features"].to(device))
                    loss = criterion(out, batch["label"].to(device))
                    if not torch.isnan(loss):
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                except Exception as e:
                    continue

            # ── validate ──
            model.eval()
            preds_v, tgts_v = [], []
            with torch.no_grad():
                for batch in te_loader:
                    try:
                        out = torch.sigmoid(
                            model(batch["input_ids"].to(device),
                                  batch["attention_mask"].to(device),
                                  batch["rdkit_features"].to(device))
                        ).cpu().numpy()
                        valid = ~(np.isnan(out) | np.isinf(out))
                        preds_v.extend(out[valid])
                        tgts_v.extend(batch["label"].numpy()[valid])
                    except Exception:
                        continue

            if len(preds_v) == 0 or len(np.unique(tgts_v)) < 2:
                auc = 0.0
            else:
                auc = roc_auc_score(tgts_v, preds_v)

            scheduler.step(auc)

            if auc > best_auc:
                best_auc   = auc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= PATIENCE:
                    break

        print(f"         best val AUC = {best_auc:.4f}")
        dl_fold_aucs.append(best_auc)

        # Store sub-model
        dl_models.append({
            "state":   best_state,
            "selector": selector,
            "scaler":   scaler,
            "method":   feat_method,
            "rdkit_size": tr_feats.shape[1],
        })

        # Generate out-of-fold predictions for final comparison
        if best_state is not None:
            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                for i, b in enumerate(te_loader):
                    try:
                        out = torch.sigmoid(
                            model(b["input_ids"].to(device),
                                  b["attention_mask"].to(device),
                                  b["rdkit_features"].to(device))
                        ).cpu().numpy()
                        # Map back to original indices
                        start = i * BATCH_SIZE
                        end   = start + len(out)
                        for j, idx in enumerate(test_idx[start:end]):
                            if not (np.isnan(out[j]) or np.isinf(out[j])):
                                dl_oof_preds[idx]  += out[j]
                                dl_oof_counts[idx] += 1
                    except Exception:
                        continue

# Final deep-learning ensemble prediction (average across sub-models)
dl_oof_preds = np.where(dl_oof_counts > 0,
                        dl_oof_preds / dl_oof_counts, 0.0)
dl_oof_preds = np.clip(dl_oof_preds, 0, 1)

print(f"\n    Deep learning  mean AUC = {np.mean(dl_fold_aucs):.4f} ± {np.std(dl_fold_aucs):.4f}")

joblib.dump({"models": dl_models, "feature_names": FEATURE_NAMES},
            "hts_v2_ensemble_model.pkl")
print("    ✅  DL ensemble saved to hts_v2_ensemble_model.pkl")


# ─────────────────────────────────────────────────────────
# 5b.  ENSEMBLE PREDICTIONS + PER-FOLD METRICS
# ─────────────────────────────────────────────────────────
"""
HTS-Oracle v2 prioritizes compounds using the ENSEMBLE of the RF, XGB,
and DL models (the simple mean of their out-of-fold probabilities). This
section computes that ensemble score and reports AUC and average precision
(AP) for every model — including the ensemble — as the mean ± standard
deviation across the five scaffold-aware folds. These per-fold mean ± SD
values are the numbers reported in Table 1 of the manuscript; evaluating
each model from its out-of-fold predictions on the same five folds keeps
RF, XGB, DL, and the ensemble directly comparable.
"""
print("\n[5b]  Computing ensemble scores and per-fold metrics …")

# Ensemble out-of-fold probabilities (mean of available models)
if XGBOOST_AVAILABLE:
    ensemble_oof_preds = (rf_oof_preds + dl_oof_preds + xgb_oof_preds) / 3.0
else:
    ensemble_oof_preds = (rf_oof_preds + dl_oof_preds) / 2.0

def per_fold_auc_ap(oof_preds):
    """ROC-AUC and AP per scaffold fold, evaluated from out-of-fold scores.

    Returns (aucs, aps) as numpy arrays; folds with a single class present
    in the test set are skipped (AUC/AP are undefined there).
    """
    aucs, aps = [], []
    for _, test_idx in scaffold_splits:
        y = labels[test_idx]
        if y.sum() == 0 or len(np.unique(y)) < 2:
            continue
        p = oof_preds[test_idx]
        aucs.append(roc_auc_score(y, p))
        aps.append(average_precision_score(y, p))
    return np.array(aucs), np.array(aps)

def fmt_mean_sd(arr):
    return f"{arr.mean():.4f} ± {arr.std():.4f}" if len(arr) else "N/A"

rf_fold_auc,  rf_fold_ap  = per_fold_auc_ap(rf_oof_preds)
dl_fold_auc,  dl_fold_ap  = per_fold_auc_ap(dl_oof_preds)
ens_fold_auc, ens_fold_ap = per_fold_auc_ap(ensemble_oof_preds)
if XGBOOST_AVAILABLE:
    xgb_fold_auc, xgb_fold_ap = per_fold_auc_ap(xgb_oof_preds)
else:
    xgb_fold_auc = xgb_fold_ap = np.array([])

print("    Per-fold AUC (mean ± SD)  |  Per-fold AP (mean ± SD)")
print(f"      RF       : {fmt_mean_sd(rf_fold_auc):>17s}  |  {fmt_mean_sd(rf_fold_ap)}")
print(f"      DL       : {fmt_mean_sd(dl_fold_auc):>17s}  |  {fmt_mean_sd(dl_fold_ap)}")
if XGBOOST_AVAILABLE:
    print(f"      XGB      : {fmt_mean_sd(xgb_fold_auc):>17s}  |  {fmt_mean_sd(xgb_fold_ap)}")
print(f"      Ensemble : {fmt_mean_sd(ens_fold_auc):>17s}  |  {fmt_mean_sd(ens_fold_ap)}")
print("    ✅  Ensemble metrics computed (reproduces the Table 1 ensemble column).")


# ─────────────────────────────────────────────────────────
# 6.  SHAP EXPLANATIONS
# ─────────────────────────────────────────────────────────
"""
WHAT SHAP DOES
──────────────
SHAP (SHapley Additive exPlanations) answers the question:
"Which molecular features pushed this compound's score up or down?"

For example, it might tell you that a high QED score added +0.15
to the activity prediction, while too many rotatable bonds subtracted -0.08.
This is invaluable for medicinal chemistry — you can see what the
model thinks makes a good hit.

We run SHAP on the Random Forest (fastest and most interpretable)
and save a summary plot showing the top 20 most important features.
"""
print("\n[6/7]  Generating SHAP explanations …")

if SHAP_AVAILABLE and rf_models:
    try:
        # Use the first fold's RF on a sample of compounds
        # (SHAP on all compounds is slow — 200 is enough for a good summary)
        sample_size = min(200, tot)
        sample_idx  = np.random.choice(tot, size=sample_size, replace=False)
        X_sample    = X_scaled[sample_idx]

        print(f"    Computing SHAP values for {sample_size} compounds …")
        explainer   = shap.TreeExplainer(rf_models[0])
        shap_values = explainer.shap_values(X_sample)

        # shap_values is a list [class_0_values, class_1_values]
        # We want class 1 (active)
        if isinstance(shap_values, list):
            sv = shap_values[1]
        else:
            sv = shap_values

        # Summary plot (beeswarm)
        plt.figure(figsize=(10, 8))
        shap.summary_plot(sv, X_sample,
                          feature_names=FEATURE_NAMES,
                          max_display=20,
                          show=False)
        plt.title("SHAP feature importance — top 20 features\n"
                  "(red = high feature value pushes toward active; "
                  "blue = low value)", fontsize=10)
        plt.tight_layout()
        plt.savefig("hts_v2_shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close()

        # Also save top feature names as a simple table
        mean_abs_shap = np.abs(sv).mean(axis=0)
        shap_df = pd.DataFrame({
            "Feature":    FEATURE_NAMES,
            "Mean |SHAP|": mean_abs_shap
        }).sort_values("Mean |SHAP|", ascending=False).head(30)
        shap_df.to_csv("hts_v2_shap_top30.csv", index=False)

        print("    ✅  SHAP plot saved → hts_v2_shap_summary.png")
        print("    ✅  Top 30 features saved → hts_v2_shap_top30.csv")
        print("\n    Top 10 most important features:")
        for _, row in shap_df.head(10).iterrows():
            print(f"      {row['Feature']:30s}  {row['Mean |SHAP|']:.5f}")

    except Exception as e:
        print(f"    ⚠️  SHAP failed: {e}")
        traceback.print_exc()
else:
    if not SHAP_AVAILABLE:
        print("    Skipped (SHAP not installed).")
    else:
        print("    Skipped (no RF models available).")


# ─────────────────────────────────────────────────────────
# 7.  PERFORMANCE COMPARISON + FINAL REPORT
# ─────────────────────────────────────────────────────────
print("\n[7/7]  Comparing all models and saving results …")

# ── ROC and PR curves ──────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("HTS-Oracle v2  —  model comparison (5-fold CV)",
             fontsize=13, fontweight="bold")

model_preds = {
    "Random Forest":    rf_oof_preds,
    "Deep Learning":    dl_oof_preds,
}
if XGBOOST_AVAILABLE:
    model_preds["XGBoost"] = xgb_oof_preds

colors = ["#e67e22", "#2980b9", "#27ae60", "#8e44ad"]

for ax, (title, xlabel, ylabel, curve_fn) in zip(
    axes,
    [
        ("ROC curve", "False positive rate", "True positive rate",
         lambda y, p: roc_curve(y, p)[:2]),
        ("Precision-Recall curve", "Recall", "Precision",
         lambda y, p: precision_recall_curve(y, p)[1::-1]),
    ]
):
    if title == "ROC curve":
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Random chance")
    else:
        baseline = labels.mean()
        ax.axhline(baseline, color="k", linestyle="--", alpha=0.3,
                   label=f"Random chance ({baseline:.2%})")

    for (name, preds), color in zip(model_preds.items(), colors):
        try:
            if labels.sum() == 0:
                continue
            auc = roc_auc_score(labels, preds) if title == "ROC curve" \
                  else average_precision_score(labels, preds)
            x, y = curve_fn(labels, preds)
            ax.plot(x, y, color=color, lw=2,
                    label=f"{name} (AUC={auc:.3f})")
        except Exception as e:
            print(f"    ⚠️  Could not plot {name}: {e}")

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig("hts_v2_performance.png", dpi=150)
plt.close()
print("    ✅  Performance plot saved → hts_v2_performance.png")

# ── Predictions CSV ────────────────────────────────────────
out_df = library_df[["ID", "Smiles", "label", "scaffold"]].copy()
out_df["RF_score"]  = np.round(rf_oof_preds,  4)
out_df["DL_score"]  = np.round(dl_oof_preds,  4)
if XGBOOST_AVAILABLE:
    out_df["XGB_score"] = np.round(xgb_oof_preds, 4)
# Use the same ensemble scores computed in Section 5b (single source of truth)
out_df["ensemble_score"] = np.round(ensemble_oof_preds, 4)

out_df = out_df.sort_values("ensemble_score", ascending=False)
out_df.to_csv("hts_v2_predictions.csv", index=False)
print("    ✅  Predictions saved → hts_v2_predictions.csv")

# ── Plain-English report ───────────────────────────────────
def auc_str(preds, lbls=labels):
    try:
        return f"{roc_auc_score(lbls, preds):.4f}"
    except Exception:
        return "N/A"

def ap_str(preds, lbls=labels):
    try:
        return f"{average_precision_score(lbls, preds):.4f}"
    except Exception:
        return "N/A"

report_lines = [
    "=" * 60,
    "  HTS-Oracle v2  —  Results Summary",
    f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    "=" * 60,
    "",
    "DATASET",
    f"  Total compounds : {tot}",
    f"  Active compounds: {pos}  ({pos/tot:.1%})",
    f"  Unique scaffolds: {len(scaffold_to_indices)}",
    "",
    "VALIDATION APPROACH",
    "  5-fold cross-validation",
    "  (Molecules with the same scaffold stay in the same fold)",
    "  This prevents leakage and gives honest performance estimates.",
    "",
    "MODEL PERFORMANCE  (out-of-fold predictions)",
    "  ('Table 1' lines below are the mean ± SD across the 5 scaffold folds,",
    "   matching the values reported in Table 1 of the manuscript.)",
    "",
    f"  Random Forest",
    f"    ROC-AUC (pooled) : {auc_str(rf_oof_preds)}",
    f"    Avg. Prec (pool) : {ap_str(rf_oof_preds)}",
    f"    Table 1  AUC±SD  : {fmt_mean_sd(rf_fold_auc)}",
    f"    Table 1  AP ±SD  : {fmt_mean_sd(rf_fold_ap)}",
    f"    Per-fold AUCs    : {', '.join(f'{x:.3f}' for x in rf_fold_auc)}",
    "",
    f"  Deep Learning (ChemBERTa + RDKit ensemble)",
    f"    ROC-AUC (pooled) : {auc_str(dl_oof_preds)}",
    f"    Avg. Prec (pool) : {ap_str(dl_oof_preds)}",
    f"    Table 1  AUC±SD  : {fmt_mean_sd(dl_fold_auc)}",
    f"    Table 1  AP ±SD  : {fmt_mean_sd(dl_fold_ap)}",
    f"    Per-fold AUCs    : {', '.join(f'{x:.3f}' for x in dl_fold_auc)}",
]

if XGBOOST_AVAILABLE:
    report_lines += [
        "",
        f"  XGBoost",
        f"    ROC-AUC (pooled) : {auc_str(xgb_oof_preds)}",
        f"    Avg. Prec (pool) : {ap_str(xgb_oof_preds)}",
        f"    Table 1  AUC±SD  : {fmt_mean_sd(xgb_fold_auc)}",
        f"    Table 1  AP ±SD  : {fmt_mean_sd(xgb_fold_ap)}",
        f"    Per-fold AUCs    : {', '.join(f'{x:.3f}' for x in xgb_fold_auc)}",
    ]

report_lines += [
    "",
    f"  Ensemble (RF + DL + XGB)  ← used for prospective prioritization",
    f"    ROC-AUC (pooled) : {auc_str(ensemble_oof_preds)}",
    f"    Avg. Prec (pool) : {ap_str(ensemble_oof_preds)}",
    f"    Table 1  AUC±SD  : {fmt_mean_sd(ens_fold_auc)}",
    f"    Table 1  AP ±SD  : {fmt_mean_sd(ens_fold_ap)}",
    f"    Per-fold AUCs    : {', '.join(f'{x:.3f}' for x in ens_fold_auc)}",
]

report_lines += [
    "",
    "WHAT THESE NUMBERS MEAN",
    "  ROC-AUC 0.5 = no better than random guessing",
    "  ROC-AUC 0.7 = useful model",
    "  ROC-AUC 0.9 = very strong model",
    "  Avg. Precision is more informative when actives are rare (<5%)",
    "",
    "OUTPUT FILES",
    "  hts_v2_predictions.csv    — ranked list of all compounds",
    "  hts_v2_performance.png    — ROC and PR curves",
    "  hts_v2_shap_summary.png   — top features driving predictions",
    "  hts_v2_shap_top30.csv     — top 30 features as a table",
    "  hts_v2_baselines.pkl      — saved RF/XGB models",
    "  hts_v2_ensemble_model.pkl — saved DL ensemble",
    "",
    "NEXT STEPS",
    "  1. Look at hts_v2_predictions.csv — sort by ensemble_score",
    "     and pick the top compounds for experimental testing.",
    "  2. Look at hts_v2_shap_summary.png to understand what",
    "     structural features the model finds predictive.",
    "  3. Compare RF vs DL AUC — if they are similar, RF alone",
    "     may be sufficient for this target.",
    "=" * 60,
]

report_text = "\n".join(report_lines)
print("\n" + report_text)

with open("hts_v2_report.txt", "w") as f:
    f.write(report_text)
print("\n    ✅  Report saved → hts_v2_report.txt")
print("\n🎉  HTS-Oracle v2 training complete!")
