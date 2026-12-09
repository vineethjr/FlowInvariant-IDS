# Weekly Progress Report — Week 2

**Project Title:** FlowInvariant-IDS: Shortcut-Suppressed Cross-Domain IoT Intrusion Detection Using Invariant Risk Learning and Uncertainty-Aware Abstention  
**Team Members:** Vineeth J, Vishnupriya K, Mekhana Rajesh  
**Project Guide:** Dr. Rafidha Rehiman K.A., Assistant Professor, DCA, CUSAT  
**Repository:** https://github.com/vineethjr/FlowInvariant-IDS  

---

## 1. Completed Tasks (Week 2 / Phase 2)
1. **Model & Metric Infrastructure (`src/models/mlp.py`, `src/models/gbm.py`, `src/training/metrics.py`):**
   - Installed `torch 2.8.0` and `lightgbm 4.6.0` in `.venv`.
   - Implemented lightweight `EdgeMLP` (<100K parameters, using `LayerNorm` instead of `BatchNorm` to avoid domain-shift statistic drift) and `LightGBM` (`class_weight='balanced'`).
   - Built imbalanced evaluation metrics: Benign Recall, Attack Recall, FPR, FNR, Macro-F1, MCC, AUROC, AUPRC (both orientations), per-attack-family recall, and Dummy Baselines (`always_attack`, `always_benign`).
2. **Reproducible 3-Fold, 5-Seed LODO ERM Baseline (`src/training/train_erm.py`):**
   - Executed 120 runs (3 Leave-One-Dataset-Out folds × 4 feature arms × 5 seeds × 2 model families) using strict source-only `log1p` + `RobustScaler` + median imputation.
   - Saved full results to `results/erm_baselines.csv` and `results/erm_per_attack.csv`.
3. **Leak-Free LODO Data Loader & Expanded Unit Tests (Mekhana Rajesh, `origin/feature` merged):**
   - Implemented `src/data/lodo_loader.py` (automated fold loading with strict `env_id` tracking and source-only `RobustScaler`/`StandardScaler` fitting) and `tests/test_lodo_loader.py` + `tests/test_phase1_unit.py`.
   - Resolved Python 3.9 type-annotation compatibility and merged into `main`; full test suite now passes **17/17 `pytest` checks** (leakage, schema, dedup, and loader verification).
4. **Key Empirical Findings (Mean Across 5 Seeds):**
   - **Dummy Trap Confirmed:** On `NF-BoT-IoT-v2`, `dummy_always_attack` achieves **83.73% Accuracy** with **0.00% Benign Recall** and **0.0000 MCC**.
   - **Shortcut Collapse Confirmed:** Stripping ports and lab artifacts (`clean` arm) causes standard ERM `EdgeMLP` to drop to **MCC = -0.0421** (`NF-BoT-IoT-v2`), **0.1007** (`NF-ToN-IoT-v2`), and **0.0633** (`NF-UNSW-NB15-v2`—a near-floor fold).
   - **Port-Bucketing (`erm_portbucket`) Preserves Shortcuts:** Coarsening ports keeps `MCC = 0.5239` (`LightGBM` on `NF-BoT-IoT-v2`) and `0.5311` (`EdgeMLP` on `NF-ToN-IoT-v2`), matching `arXiv:2607.00553`.

## 2. Plan for Next Week (Week 3 / Phase 3)
- Implement **Planted-Shortcut Sanity Test** on synthetic data first.
- Implement and tune **IRMv1**, **V-REx**, and **GroupDRO** on `EdgeMLP` (and GroupDRO-style reweighting on `LightGBM`) using **source validation data only**.
