# Weekly Progress Report — Week 4

**Project Title:** FlowInvariant-IDS: Shortcut-Suppressed Cross-Domain IoT Intrusion Detection Using Invariant Risk Learning and Uncertainty-Aware Abstention  
**Team Members:** Vineeth J, Vishnupriya K, Mekhana Rajesh  
**Project Guide:** Dr. Rafidha Rehiman K.A., Assistant Professor, DCA, CUSAT  
**Repository:** https://github.com/vineethjr/FlowInvariant-IDS  

---

## 1. Completed Tasks (Week 4 / Phase 4: SHAP Shortcut Audit)
1. **Merged & Validated SHAP Audit Pipeline (`src/explainability/shap_audit.py`, `docs/metrics.md`, `tests/test_shap_audit.py`):**
   - Installed `shap 0.49.1` and verified all **21/21 `pytest` unit and leakage tests pass**.
   - Added same-model-family safeguards and unstable-feature relocation tracking (`top_relocated_features`) per Correction C6.
2. **Planted-Shortcut SHAP & Permutation Validation (`results/phase4_planted_audit.csv`):**
   - Verified on synthetic data where the planted trick flips on the unseen target:
     - `ERM`: `target_mcc = -0.5752`, `scr_planted_spu = 0.4553`, `perm_drop_inv_mcc = 0.0829`
     - `V-REx`: `target_mcc = +0.2924`, `scr_planted_spu = 0.3711`, `perm_drop_inv_mcc = 0.4814`
3. **Real `NF-*-v2` Shortcut Relocation Proof (`results/phase4_real_audit.csv`, `results/phase4_relocation.csv`):**
   - **Proved Shortcut Relocation (`SRI > 0`) when dropping ports (`erm_all -> erm_noport`):**
     - Fold `NF-ToN-IoT-v2`: `LightGBM` artifact share jumped from `0.5498` to `0.5818` (**`SRI = +0.0319`**); `EdgeMLP` jumped from `0.2043` to `0.2479` (**`SRI = +0.0436`**).
     - Fold `NF-BoT-IoT-v2`: `LightGBM` artifact share jumped from `0.5583` to `0.6435` (**`SRI = +0.0852`**, driven by `MAX_TTL` `+0.0966` and `TCP_WIN_MAX_IN` `+0.0411`); `EdgeMLP` jumped from `0.2326` to `0.3161` (**`SRI = +0.0836`**).
   - **Permutation Validation (`results/phase4_permutation.csv`):** Confirmed top-3 SHAP features on `clean` Invariant `EdgeMLP` models (`MIN_IP_PKT_LEN`, `TCP_FLAGS`, `SERVER_TCP_FLAGS`, `DST_TO_SRC_SECOND_BYTES`) cause **0.14–0.37 MCC drops** when permuted, confirming genuine behavioral reliance.

## 2. Plan for Next Week (Week 5 / Phase 5)
- Implement **Source-Calibrated Mondrian Conformal Prediction** (`{Benign}`, `{Attack}`, `{Abstain}`) and compare empirical coverage, abstention rate, selective FNR, and risk–coverage curves against max-softmax, entropy, and ensemble-disagreement baselines.
