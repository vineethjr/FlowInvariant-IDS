# FlowInvariant-IDS

**Shortcut-Suppressed Cross-Domain IoT Intrusion Detection Using Invariant Risk Learning and Uncertainty-Aware Abstention**

- **Institution:** Department of Computer Applications (DCA), Cochin University of Science and Technology (CUSAT)
- **Team:** Vineeth J, Vishnupriya K, Mekhana Rajesh
- **Project Guide:** Dr. Rafidha Rehiman K.A., Assistant Professor, DCA, CUSAT

## Current Progress (Phase 1: Data & Leakage Hygiene)
- Out-of-core DuckDB inspection and feature-space near-duplicate removal across `NF-UNSW-NB15-v2`, `NF-ToN-IoT-v2`, and `NF-BoT-IoT-v2` (57.09M raw flows -> ~1.24M unique flows).
- Host-grouped (`IPV4_SRC_ADDR`) block-wise 70/15/15 splits with automated `pytest` leakage checks (`tests/test_no_leakage.py`).
- Source-only single-feature stump audit (`src/data/stump_audit.py`) identifying lab shortcuts (`MIN_TTL`, `MAX_TTL`, `TCP_WIN_MAX_IN/OUT`).

## Quick Setup
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -v
```
