"""Phase 1: Source-only single-feature 'stump' audit.

For each dataset individually (train -> val, zero cross-target peeking),
trains a depth-1 DecisionTreeClassifier on each single feature and reports
Balanced Accuracy and MCC to identify potential shortcut / artifact columns.
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef
from sklearn.tree import DecisionTreeClassifier

PROCESSED_DIR = Path("data/processed")
RESULTS_PATH = Path("results/stump_audit.csv")
DATASETS = ["NF-UNSW-NB15-v2", "NF-ToN-IoT-v2", "NF-BoT-IoT-v2"]
EXCLUDE_FROM_STUMP = {"IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Label", "Attack", "split"}


def audit_dataset_stumps(con: duckdb.DuckDBPyConnection, name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{name}_splits.parquet"
    train_df = con.execute(
        f"SELECT * FROM read_parquet('{path.as_posix()}') WHERE split = 'train'"
    ).df()
    val_df = con.execute(
        f"SELECT * FROM read_parquet('{path.as_posix()}') WHERE split = 'val'"
    ).df()

    # Subsample deterministically if > 250k rows so stump sweep stays fast
    if len(train_df) > 250_000:
        train_df = train_df.sample(n=250_000, random_state=42)
    if len(val_df) > 100_000:
        val_df = val_df.sample(n=100_000, random_state=42)

    features = [c for c in train_df.columns if c not in EXCLUDE_FROM_STUMP]
    y_tr = train_df["Label"].to_numpy()
    y_va = val_df["Label"].to_numpy()

    rows = []
    for feat in features:
        x_tr = train_df[[feat]].astype(np.float64).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e30, 1e30).to_numpy()
        x_va = val_df[[feat]].astype(np.float64).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e30, 1e30).to_numpy()

        clf = DecisionTreeClassifier(max_depth=1, class_weight="balanced", random_state=42)
        clf.fit(x_tr, y_tr)
        preds = clf.predict(x_va)

        bacc = balanced_accuracy_score(y_va, preds)
        mcc = matthews_corrcoef(y_va, preds)
        rows.append({"feature": feat, "bal_acc": bacc, "mcc": mcc})

    res = pd.DataFrame(rows).sort_values("bal_acc", ascending=False).reset_index(drop=True)
    return res


def main() -> None:
    con = duckdb.connect()
    summary_frames = []
    for name in DATASETS:
        df = audit_dataset_stumps(con, name)
        print(f"\n=== Top 12 Single-Feature Stumps on {name} (train -> val) ===")
        print(df.head(12).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        df_renamed = df.rename(columns={"bal_acc": f"{name}_bacc", "mcc": f"{name}_mcc"})
        summary_frames.append(df_renamed.set_index("feature"))

    merged = pd.concat(summary_frames, axis=1)
    merged["mean_bacc"] = merged[[f"{n}_bacc" for n in DATASETS]].mean(axis=1)
    merged = merged.sort_values("mean_bacc", ascending=False)
    print("\n=== Top 15 Features by Mean Single-Feature Balanced Accuracy ===")
    print(merged.head(15).to_string(float_format=lambda x: f"{x:.4f}"))

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(RESULTS_PATH, index_label="feature")
    print(f"\nSaved stump audit results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
