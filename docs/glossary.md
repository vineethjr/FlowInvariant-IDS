# FlowInvariant-IDS: Plain-Language Glossary

This file grows with us in every phase. Every technical word is explained in one simple sentence.

---

## Phase 0: The Basics

- **Network Flow:** A summary card of one conversation between two computers (who talked, for how long, and how many bytes were sent), without reading the private message inside.
- **Intrusion Detection System (IDS):** A digital security guard that watches network flows and raises an alarm when a conversation looks like a cyberattack.
- **Machine Learning (ML) Model:** A computer program that learns patterns from past examples instead of following hand-written if-else rules.
- **Train Set:** The practice textbook and sample questions the model studies from to learn patterns.
- **Validation Set:** A mock exam taken during practice to tune settings, without peeking at the final exam.
- **Test Set:** The final exam paper that the model sees only once at the very end to check how well it actually learned.
- **Shortcut:** A lazy trick or coincidence in the practice data (like a specific port number or TTL value) that helps the model guess right in practice, but fails in the real world.
- **Data Leakage:** Accidentally letting hints or answers from the final exam leak into the practice study material, making the score look fake-good.
- **Domain:** One specific network environment (with its own computers, routers, and traffic habits), like one particular school or office building.
- **Cross-Domain Testing:** Training the security guard in one building and testing them in a completely new building they have never visited before.
- **Leave-One-Dataset-Out (LODO):** A testing rule where we train on all datasets except one, and save that unseen dataset strictly as the final exam.

---

## Phase 1: The Data

- **Dataset Schema:** The exact list of column names, meanings, and units in a data table (all 3 of our datasets share the same 43 NetFlow v2 columns).
- **Class Imbalance:** When one label appears way more often than the other (like 99 attack cards for every 1 safe card).
- **Deduplication:** Removing exact or near-identical photocopies of the same flow so the model cannot memorize repeated rows.
- **Block-Wise Split:** Grouping flows by the same computer/session and keeping each whole group together in either train, validation, or calibration—never splitting a group across both.
- **Single-Feature Stump:** A tiny one-rule test that checks if a single column all by itself can predict "Attack" on the training data (used to spot sneaky shortcuts).
- **Polars:** A fast Python table library that streams huge files in small chunks so a 16 GB RAM laptop does not crash.

---

## Phase 2: Baselines & Metrics

- **Classifier:** A model that looks at a network flow's numbers and puts it into a bucket: Safe (`0`) or Attack (`1`).
- **Empirical Risk Minimization (ERM):** Normal everyday training where the model simply tries to get as many training answers right as possible, even if it uses shortcuts.
- **Benign Recall:** Out of all truly Safe flows, the fraction the guard correctly lets pass without a false alarm.
- **Attack Recall:** Out of all truly Attack flows, the fraction the guard successfully catches.
- **False Positive Rate (FPR):** Out of all truly Safe flows, the fraction the guard wrongly blocks as attacks (`1 - Benign Recall`).
- **MCC (Matthews Correlation Coefficient):** A balanced report-card score from `-1` to `+1` that only looks good when the guard gets *both* Safe and Attack flows right (`0` means random guessing).
- **AUROC & AUPRC:** Scores from `0` to `1` that measure how well the guard ranks Attacks higher than Safe flows across all possible alarm thresholds.
- **Dummy Baseline:** A super-simple "always guess Attack" or "always guess Safe" rule used as a sanity floor so we never celebrate a useless model.

---

## Phase 3: Invariance Methods

- **IRMv1 (Invariant Risk Minimization):** A training rule that penalizes the model whenever its best decision rule differs between source networks, pushing it to ignore network-specific shortcuts.
- **V-REx (Variance Risk Extrapolation):** A training rule that adds a penalty when the model's error rate is uneven across source networks, forcing equal performance on both.
- **GroupDRO (Group Distributionally Robust Optimization):** A training rule that gives extra attention to whichever source network the model is currently struggling on most.
- **Planted-Shortcut Test:** A small fake-data sanity check where we deliberately plant a trick column that flips on the test network, to verify our anti-cheat methods actually work before running real data.
- **Penalty Annealing:** Training normally (ERM) for the first few rounds so the model learns basic patterns, then turning on the anti-cheat penalty smoothly.

---

## Phase 4: Shortcut Audit

- **SHAP (SHapley Additive exPlanations):** A fair credit-sharing score that tells us how much each column helped push the model's decision toward Attack or Safe.
- **Shortcut Concentration Ratio (SCR):** The fraction (from `0` to `1`) of a model's total SHAP credit that goes to known shortcut/artifact columns.
- **Shortcut Relocation Index (SRI):** How much the model's reliance on *secondary* artifact columns (like TTL or TCP window size) increased after removing primary shortcuts like ports.
- **Permutation Test:** Shuffling one column randomly like a deck of cards to prove whether the model actually depends on that column to make its predictions.
