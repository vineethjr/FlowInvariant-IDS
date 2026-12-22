# FlowInvariant-IDS: Verified Research Paper Study Guide

This guide organizes all verified research papers supporting **FlowInvariant-IDS** into four simple study groups for **Vineeth, Mekhana, and Vishnupriya** to present to **Dr. Rafidha Rehiman K.A.**

> **Integrity Note:** Only verified identifiers, abstracts, and excerpts from our research audit are listed below. Where only abstracts/excerpts were reviewed (full PDFs not read), that is explicitly marked.

---

## Group 1: Why Normal IDS Models Fail on New Networks (Core Motivation)

1. **Hakim, M. A., Uddin, M. S., & Anis, T. I. (2026)** — *Cross-Domain Generalization Failure in Lightweight Intrusion Detection Models for IIoT Networks*
   - **Link:** [`arXiv:2607.00553`](https://arxiv.org/abs/2607.00553) | **Code:** [GitHub Repo](https://github.com/logicsame/Cross-Domain-Generalization-Failure-in-Lightweight-Intrusion-Detection-Models-for-IIoT-Networks)
   - **Scope Verified:** Abstract and excerpts verified (full PDF not read).
   - **Plain-English Summary:** Trained 4 lightweight IIoT IDS models on `Edge-IIoTset` and tested them on `Gotham` and `WUSTL-IIoT-2021`. In-domain F1 (~0.97) collapsed to **0.09–0.28** cross-domain. SHAP analysis proved models relied on **coarse port buckets** (96×–435× more common in source attacks), showing port-coarsening **relocates rather than removes** shortcuts.
   - **How It Supports Us:** Directly motivates our `erm_portbucket` arm, our **SHAP Shortcut Concentration/Relocation (`SCR`/`SRI`)** audit, and our move toward invariant training + abstention (which this paper did *not* do).

2. **Hossain, M. Z., Khan, M. A. R., Islam, M. R., Islam, S. M. S., & Gedeon, T. (2026)** — *Assessing Generalisation Capability of Machine Learning Models for Intrusion Detection*
   - **Link:** [`arXiv:2605.04407`](https://arxiv.org/abs/2605.04407)
   - **Scope Verified:** Abstract and summary verified.
   - **Plain-English Summary:** Tested Random Forest, Logistic Regression, and Naive Bayes on `UNSW-NB15` and `TON_IoT`. Random Forest hit **95.08%** (`UNSW-NB15`) and **99.79%** (`TON_IoT`) in-domain, but dropped **below 40% accuracy** cross-dataset.
   - **How It Supports Us:** Proves that high single-dataset accuracy is a mirage—justifying our Leave-One-Dataset-Out (LODO) evaluation.

3. **Layeghy, S., & Portmann, M. (2022)** — *On the Generalisability of Machine Learning-based Network Intrusion Detection Systems*
   - **Link:** [`arXiv:2205.04112`](https://arxiv.org/abs/2205.04112)
   - **Plain-English Summary:** Evaluated cross-domain generalization across NetFlow NIDS datasets (`UNSW-NB15`, `ToN-IoT`, `BoT-IoT`) and used SHAP plots to show asymmetric domain-shift failures.
   - **How It Relates to Us:** Foundational cross-domain `NF-*` + SHAP baseline that we must cite and extend with deduplication, host-block splits, invariant training, and abstention.

4. **Additional Cross-Domain IDS Overlap to Cite & Differentiate From:**
   - **DI-NIDS** ([`arXiv:2210.08252`](https://arxiv.org/abs/2210.08252)) & **Roy et al. (2023)** ([`arXiv:2312.17300`](https://arxiv.org/abs/2312.17300)) — Domain-invariant / cross-domain NIDS baselines.
   - **Bibi et al. (2025)** *(record only)*; **HTCCA** (`DOI: 10.1007/s11416-026-00692-3`); **Frontiers in AI (2026)** (`DOI: 10.3389/frai.2026.1928858`); [`arXiv:2609.13511`](https://arxiv.org/abs/2609.13511) *(authorship unconfirmed)*.

---

## Group 2: Our Standardized Datasets

5. **Sarhan, M., Layeghy, S., & Portmann, M. (2022)** — *Towards a Standard Feature Set for Network Intrusion Detection System Datasets*
   - **Link:** [`arXiv:2101.11315`](https://arxiv.org/abs/2101.11315) | **Data:** [UQ NIDS Portal](https://staff.itee.uq.edu.au/marius/NIDS_datasets/)
   - **Plain-English Summary:** Introduced the 43-feature NetFlow v2 standard (`nProbe`) used in `NF-UNSW-NB15-v2`, `NF-ToN-IoT-v2`, and `NF-BoT-IoT-v2` so models can be tested across networks without tool-extraction mismatches.
   - **How It Supports Us:** Provides the exact 3 open datasets we verified, deduplicated (57.09M → ~1.24M unique flows), and split by host blocks.

---

## Group 3: "Anti-Cheat" Invariant Learning Theory (Why We Test Honestly)

6. **Arjovsky, M., Bottou, L., Gulrajani, D., & Lopez-Paz, D. (2019)** — *Invariant Risk Minimization (IRM)*
   - **Code:** [facebookresearch/InvariantRiskMinimization](https://github.com/facebookresearch/InvariantRiskMinimization)
   - **Plain-English Summary:** Proposed training models so the best classifier is the same across multiple environments, aiming to ignore environment-specific shortcuts.

7. **Rosenfeld, E., Ravikumar, P., & Risteski, A. (ICLR 2021)** — *The Risks of Invariant Risk Minimization*
   - **Link:** [`arXiv:2010.05761`](https://arxiv.org/abs/2010.05761)
   - **Plain-English Summary:** Proved mathematically that when you have **few training environments** ($E \le d_{\text{env}}$), IRM has **no guarantee** and can still memorize shortcuts.
   - **How It Supports Us:** Explains *why* our project asks *"Do IRM/V-REx/GroupDRO actually work with 2 source NetFlow datasets?"* rather than falsely assuming they always succeed.

8. **Chen et al. (2021)** ([`arXiv:2106.09913`](https://arxiv.org/abs/2106.09913)) & **Gulrajani & Lopez-Paz (2020, DomainBed)** *(verified via citing paper; [GitHub](https://github.com/facebookresearch/DomainBed))*
   - **Plain-English Summary:** Showed that under fair, leak-free validation, ERM is surprisingly hard to beat unless invariance penalties are carefully validated on source data.

---

## Group 4: Uncertainty, Conformal Prediction & 2026 Related Work

9. **Gowroju, S., et al. (2026)** — *Invariant state modelling for robust adaptive intrusion detection in software-defined internet of things environments (RADIUS)*
   - **Link:** *Scientific Reports*, Vol. 16, Art. 25826, [`DOI: 10.1038/s41598-026-55503-y`](https://doi.org/10.1038/s41598-026-55503-y)
   - **Scope Verified:** Abstract verified (full methods behind paywall, not read).
   - **Plain-English Summary:** Combines Temporal Convolution + Adaptive State Transition + Extreme Value Theory (EVT) conformal bounds for SD-IoT traffic.
   - **How We Differ:** RADIUS models SD-IoT temporal state transitions, whereas we test tabular `IRMv1/V-REx/GroupDRO` + `SHAP SCR/SRI` + Mondrian Conformal Prediction on standardized `NF-*-v2` flows.

10. **Li, Z. (2026)** — *Robust Conformal Intrusion Detection via Traffic-Aware Calibration and Attack-Orbit Invariance*
    - **Link:** [`arXiv:2609.19241`](https://arxiv.org/abs/2609.19241)
    - **Plain-English Summary:** Applies conformal prediction to handle **adversarial traffic perturbations** on LLM-based IDS.
    - **Important Rule:** Cite this only as related conformal IDS work—it is about *adversarial attacks*, **not** moving to a new network domain.

11. **Alshahrani, A., Fathi, H., Al Tawil, A., & Edinat, A. (2026)** — *Leaner but Weaker? Metaheuristic Feature Selection and the Adversarial Robustness of IoT Intrusion Detection*
    - **Link:** *Sensors*, 26(23), 7474, [`DOI: 10.3390/s26237474`](https://doi.org/10.3390/s26237474)
    - **Plain-English Summary:** Evaluates metaheuristic feature selection on `CICIoT2023`, `ToN-IoT`, and `UNSW-NB15` under adversarial evasion (background/related work only).
