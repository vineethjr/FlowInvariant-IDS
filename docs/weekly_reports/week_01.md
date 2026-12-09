# Weekly Progress Report — Week 1

**Project Title:** FlowInvariant-IDS: Shortcut-Suppressed Cross-Domain IoT Intrusion Detection Using Invariant Risk Learning and Uncertainty-Aware Abstention  
**Team Members:** Vineeth J, Vishnupriya K, Mekhana Rajesh  
**Project Guide:** Dr. Rafidha Rehiman K.A., Assistant Professor, DCA, CUSAT  
**Repository:** https://github.com/vineethjr/FlowInvariant-IDS  

---

## 1. Completed Tasks (Week 1)
1. **Literature Verification & Research Scope Finalization:**
   - Verified core 2024–2026 references (`arXiv:2607.00553`, `arXiv:2605.04407`, `arXiv:2101.11315`, `arXiv:2609.19241`, `DOI: 10.1038/s41598-026-55503-y`) and submitted the printed Project Abstract to the guide.
2. **Environment & GitHub Setup:**
   - Configured Python 3.9.1 virtual environment (`.venv`) with `duckdb 1.4.5`, `pyarrow 21.0.0`, `scikit-learn 1.6.1`, `pandas 2.3.3`, `numpy 2.0.2`, and `pytest 8.4.2`.
   - Initialized public GitHub repository (`FlowInvariant-IDS`) with all 3 team members added as collaborators and multi-GB raw data safely excluded via `.gitignore`.
3. **Dataset Acquisition & Streaming Inspection (`src/data/inspect_raw.py`):**
   - Downloaded and verified all three UQ NetFlow v2 datasets (43 standardized features + `Label` + `Attack`, 0 NULLs):
     - `NF-UNSW-NB15-v2.csv`: 2,390,275 rows (96.02% Benign / 3.98% Attack)
     - `NF-ToN-IoT-v2.csv`: 16,940,496 rows (36.01% Benign / 63.99% Attack)
     - `NF-BoT-IoT-v2.csv`: 37,763,497 rows (0.36% Benign / 99.64% Attack)
4. **Feature-Space Deduplication (`src/data/dedup.py`):**
   - Removed near-duplicate flood rows across the 37 non-identity flow features + `Label`:
     - `NF-UNSW-NB15-v2`: 2,390,275 → **104,029** unique rows (95.65% removed)
     - `NF-ToN-IoT-v2`: 16,940,496 → **1,042,057** unique rows (93.85% removed)
     - `NF-BoT-IoT-v2`: 37,763,497 → **95,718** unique rows (99.75% removed)
5. **Host-Block Splits & Leakage Tests (`src/data/lodo_splits.py`, `tests/test_no_leakage.py`):**
   - Built host-grouped (`IPV4_SRC_ADDR`) 70/15/15 splits with zero host overlap and both classes in every split (`7/7 pytest` checks passing).
6. **Source-Only Single-Feature Stump Audit (`src/data/stump_audit.py`):**
   - Confirmed `MIN_TTL` / `MAX_TTL` (0.8719 mean Balanced Accuracy) and `TCP_WIN_MAX_OUT` (0.8135) act as strong single-feature lab shortcuts.

## 2. Plan for Next Week (Week 2 / Phase 2)
- Install PyTorch and LightGBM in `.venv`.
- Train and evaluate reproducible **ERM Cross-Domain Baselines** (`ERM-All`, `ERM-NoPort`, `ERM-NoPort-NoArtifacts`, `ERM-PortBucket`, plus Dummy Baselines) across all 3 Leave-One-Dataset-Out folds and 5 random seeds.
