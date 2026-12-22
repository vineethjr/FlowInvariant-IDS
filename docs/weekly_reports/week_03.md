# Weekly Progress Report — Week 3

**Project Title:** FlowInvariant-IDS: Shortcut-Suppressed Cross-Domain IoT Intrusion Detection Using Invariant Risk Learning and Uncertainty-Aware Abstention  
**Team Members:** Vineeth J, Vishnupriya K, Mekhana Rajesh  
**Project Guide:** Dr. Rafidha Rehiman K.A., Assistant Professor, DCA, CUSAT  
**Repository:** https://github.com/vineethjr/FlowInvariant-IDS  

---

## 1. Completed Tasks (Week 3 / Phase 3: Invariance Methods)
1. **Implemented Environment-Invariant Losses (`src/models/losses.py`):**
   - Implemented `IRMv1` (Arjovsky et al., 2019 gradient penalty), `V-REx` (variance of environment losses), and `GroupDRO` (exponential-gradient worst-environment reweighting) for `EdgeMLP`, plus `GroupDRO`-style environment reweighting for `LightGBM`.
2. **Planted-Shortcut Sanity Test (`src/training/planted_shortcut_test.py` -> `results/planted_shortcut.csv`):**
   - Verified on a synthetic 2-source, 1-target dataset where a planted shortcut flips from 95%/80% in source to 10% in unseen target:
     - `ERM` collapsed: `Macro-F1 = 0.2946`, **`MCC = -0.4041`**
     - `GroupDRO`: `Macro-F1 = 0.6287`, **`MCC = +0.2640`**
     - `IRMv1`: `Macro-F1 = 0.6468`, **`MCC = +0.2958`**
     - `V-REx`: `Macro-F1 = 0.6656`, **`MCC = +0.3334`**
3. **Real 3-Fold, 5-Seed LODO Invariance Experiments (`src/training/train_invariant.py` -> `results/invariant_results.csv`):**
   - Used strictly the `clean` 29-feature arm and $E = 2$ source datasets (never protocol strata), tuning hyperparameters strictly on `src_val` worst-environment MCC.
   - **Honest Findings (Mean Across 5 Seeds vs. Phase 2 `clean` ERM):**
     - `NF-BoT-IoT-v2`: `EdgeMLP` improved from `-0.0421` (`clean` ERM) to **`+0.0760` (`V-REx`)**, `+0.0596` (`GroupDRO`), `+0.0549` (`IRMv1`). `LightGBM GroupDRO-Reweight` reached `0.1374` MCC (`0.7206` AUROC vs. `0.7053` ERM).
     - `NF-ToN-IoT-v2`: `EdgeMLP GroupDRO` reached `0.1124` MCC (vs. `0.1007` ERM); `V-REx` (`0.1008`) and `IRMv1` (`0.0938`) were near ERM.
     - `NF-UNSW-NB15-v2` (near-floor fold): `EdgeMLP V-REx` (`0.0795` MCC) and `IRMv1` (`0.0751`) slightly edged ERM (`0.0633`), remaining near the floor as expected.
   - **Scientific Takeaway:** Consistent with Rosenfeld et al. (ICLR 2021), with only $E = 2$ source datasets, invariance penalties provide modest gains on `EdgeMLP` but **do not solve** cross-domain shift on their own—strongly motivating Phase 4 (SHAP shortcut audit) and Phase 5 (uncertainty abstention).

## 2. Plan for Next Week (Week 4 / Phase 4)
- Define **Shortcut Concentration Ratio (SCR)** and **Shortcut Relocation Index (SRI)** in `docs/metrics.md`.
- Implement and validate SHAP shortcut auditing (`permutation tests` + `planted-shortcut` verification) across ERM and Invariant models.
