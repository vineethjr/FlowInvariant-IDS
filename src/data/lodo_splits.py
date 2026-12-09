"""Phase 1: Block-wise (host-grouped) 70/15/15 split builder per dataset.

Groups flows by IPV4_SRC_ADDR so no host appears in more than one split
(train, val, cal), preventing session/host leakage.
Uses greedy balanced assignment by host class counts so all splits retain
both Benign (0) and Attack (1) examples even when unique hosts are few (e.g. 20).
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

PROCESSED_DIR = Path("data/processed")
DATASETS = ["NF-UNSW-NB15-v2", "NF-ToN-IoT-v2", "NF-BoT-IoT-v2"]
SEED = 42


def assign_host_blocks(host_df: pd.DataFrame, seed: int = SEED) -> dict[str, str]:
    """Assign each unique IPV4_SRC_ADDR to train (70%), val (15%), or cal (15%)."""
    rng = np.random.default_rng(seed)
    # Sort hosts so attack-carrying hosts are distributed first, then by volume
    host_df = host_df.sample(frac=1.0, random_state=seed).sort_values(
        by=["n_attack", "n_benign"], ascending=False
    )

    targets = {"train": 0.70, "val": 0.15, "cal": 0.15}
    total_b = max(host_df["n_benign"].sum(), 1)
    total_a = max(host_df["n_attack"].sum(), 1)

    counts = {s: {"b": 0, "a": 0, "hosts": 0} for s in targets}
    mapping: dict[str, str] = {}

    for _, row in host_df.iterrows():
        ip = row["IPV4_SRC_ADDR"]
        b, a = int(row["n_benign"]), int(row["n_attack"])
        # If any split still lacks attack (or benign) flows and this host has them, prioritize it
        candidates = list(targets.keys())
        if a > 0:
            missing_a = [s for s in candidates if counts[s]["a"] == 0]
            if missing_a:
                candidates = missing_a
        if b > 0 and len(candidates) == len(targets):
            missing_b = [s for s in candidates if counts[s]["b"] == 0]
            if missing_b:
                candidates = missing_b

        best_split = None
        best_score = -1e18
        for s in candidates:
            frac = targets[s]
            b_deficit = frac - (counts[s]["b"] / total_b)
            a_deficit = frac - (counts[s]["a"] / total_a)
            score = (b_deficit * (1 if b > 0 else 0.1)) + (a_deficit * (1 if a > 0 else 0.1))
            score += rng.uniform(-1e-6, 1e-6)
            if score > best_score:
                best_score = score
                best_split = s
        mapping[ip] = best_split
        counts[best_split]["b"] += b
        counts[best_split]["a"] += a
        counts[best_split]["hosts"] += 1

    return mapping


def build_splits_for_dataset(con: duckdb.DuckDBPyConnection, name: str) -> None:
    in_parquet = PROCESSED_DIR / f"{name}_dedup.parquet"
    out_parquet = PROCESSED_DIR / f"{name}_splits.parquet"

    host_df = con.execute(
        f"""
        SELECT IPV4_SRC_ADDR,
               SUM(CASE WHEN Label = 0 THEN 1 ELSE 0 END) AS n_benign,
               SUM(CASE WHEN Label = 1 THEN 1 ELSE 0 END) AS n_attack
        FROM read_parquet('{in_parquet.as_posix()}')
        GROUP BY IPV4_SRC_ADDR
        """
    ).df()

    mapping = assign_host_blocks(host_df, seed=SEED)
    map_df = pd.DataFrame(
        {"IPV4_SRC_ADDR": list(mapping.keys()), "split": list(mapping.values())}
    )
    con.register("host_map", map_df)
    con.execute(
        f"""
        COPY (
            SELECT d.*, m.split
            FROM read_parquet('{in_parquet.as_posix()}') d
            JOIN host_map m USING (IPV4_SRC_ADDR)
        ) TO '{out_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    con.unregister("host_map")

    summary = con.execute(
        f"""
        SELECT split,
               COUNT(*) AS rows,
               COUNT(DISTINCT IPV4_SRC_ADDR) AS hosts,
               SUM(CASE WHEN Label = 0 THEN 1 ELSE 0 END) AS benign,
               SUM(CASE WHEN Label = 1 THEN 1 ELSE 0 END) AS attack
        FROM read_parquet('{out_parquet.as_posix()}')
        GROUP BY split
        ORDER BY split
        """
    ).df()
    print(f"\n=== Block-Wise Splits: {name} ===")
    print(summary.to_string(index=False))


def main() -> None:
    con = duckdb.connect()
    for name in DATASETS:
        build_splits_for_dataset(con, name)


if __name__ == "__main__":
    main()
