# Shortcut Audit Metrics (`SCR` & `SRI`)

To verify whether invariant risk learning (`IRMv1`, `V-REx`, `GroupDRO`) actually suppresses testbed shortcuts rather than just shifting reliance to other artifacts, we define two SHAP-based audit metrics.

Let $\phi_{i,j}$ be the SHAP attribution of feature $j$ on flow $i$ across $N$ evaluated flows, and let the global importance of feature $j$ be:

$$I_j = \frac{1}{N} \sum_{i=1}^{N} |\phi_{i,j}|$$

---

## 1. Shortcut Concentration Ratio (`SCR`)

Given a set of known shortcut/artifact features $S$ (e.g., ports `L4_SRC_PORT`/`L4_DST_PORT`, port buckets, `MIN_TTL`, `MAX_TTL`, `TCP_WIN_MAX_IN`, `TCP_WIN_MAX_OUT`, or a planted synthetic shortcut) and all model input features $F$:

$$\text{SCR}(S, F) = \frac{\sum_{j \in S \cap F} I_j}{\sum_{j \in F} I_j}$$

- **Range:** $[0, 1]$
- **Interpretation:** Fraction of total model attribution explained by shortcut features.
  - $\text{SCR} \to 1$: Model relies almost entirely on shortcuts.
  - $\text{SCR} \to 0$: Model ignores shortcuts and relies on behavioral flow features.
- **Success Criterion:** Invariant models (`IRMv1`, `V-REx`, `GroupDRO`) should achieve lower $\text{SCR}$ than `ERM` on the planted-shortcut test and lower artifact $\text{SCR}$ on real LODO folds.

---

## 2. Shortcut Relocation Index (`SRI`)

Removing primary shortcuts (e.g., dropping ports from `erm_all` to `erm_noport`) can cause models to **relocate** reliance onto secondary lab artifacts $S_{\text{sec}}$ (such as `MIN_TTL`, `MAX_TTL`, `TCP_WIN_MAX_IN/OUT`) instead of true behavioral features.

Let $I_{\text{base}}(S_{\text{sec}})$ and $I_{\text{masked}}(S_{\text{sec}})$ be the normalized SHAP share on secondary artifacts before and after removing primary shortcuts (or comparing `ERM` vs. an Invariant model):

$$\text{SRI}(S_{\text{sec}}) = \text{SCR}_{\text{after}}(S_{\text{sec}}) - \text{SCR}_{\text{before}}(S_{\text{sec}})$$

- **Interpretation:**
  - $\text{SRI} > 0$: Shortcut reliance **relocated** onto secondary artifacts (bad — e.g., `erm_portbucket` or `erm_noport` shifting weight onto TTL/window size).
  - $\text{SRI} \le 0$: No relocation; reliance stayed flat or decreased onto genuine behavioral features (good).

---

## 3. Permutation Sanity Check

To confirm that a shortcut feature $s \in S$ truly drives predictions (not just noisy SHAP values), we permute column $s$ on source/target validation data and measure the drop in MCC ($\Delta \text{MCC}_s$) alongside $I_s$, verifying statistical significance via repeated random permutations.

---

## 4. Methodological Safeguards (Correction C6)

1. **Same-Model-Family Comparison Only:** Never compare raw `TreeSHAP` (`LightGBM`) magnitudes directly against `GradientExplainer` (`EdgeMLP`) magnitudes; evaluate `SCR` and `SRI` **within** each model family (`EdgeMLP` vs. `EdgeMLP`, `LightGBM` vs. `LightGBM`), or use one common model-agnostic explainer.
2. **Grouped & Unstable-Feature SRI:** In addition to pre-chosen secondary artifacts ($S_{\text{sec}}$), compute `SRI` over **any unstable high-signal feature** whose cross-domain importance spikes unexpectedly after removing primary shortcuts.
3. **Two-Stage Validation:** Validate `SCR`, `SRI`, and permutation drops on the **synthetic planted-shortcut model** first (confirming `ERM` has high planted-shortcut `SCR` while `V-REx`/`IRMv1` drop it), before auditing real `NF-*-v2` LODO models.