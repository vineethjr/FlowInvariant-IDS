"""Phase 1: Canonical NetFlow v2 feature groups and exclusion rules."""

IDENTITY_COLS = [
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "DNS_QUERY_ID",
    "FTP_COMMAND_RET_CODE",
]

# Candidate artifact features (verified/refined via source-only stump tests)
DEFAULT_ARTIFACT_COLS = [
    "MIN_TTL",
    "MAX_TTL",
    "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT",
    "DNS_QUERY_TYPE",
    "DNS_TTL_ANSWER",
    "ICMP_TYPE",
    "ICMP_IPV4_TYPE",
]

TARGET_COLS = ["Label", "Attack"]
META_COLS = ["split"]


def get_feature_sets(all_columns: list[str], artifact_cols: list[str] = None) -> dict[str, list[str]]:
    """Return feature lists for the experimental arms.

    - ERM-All (leaky reference): all 43 numeric/NetFlow features except raw IPs & IDs,
      keeping L4_SRC_PORT and L4_DST_PORT.
    - ERM-NoPort: excludes all 6 IDENTITY_COLS (IPs, ports, DNS_QUERY_ID, FTP_COMMAND_RET_CODE).
    - ERM-NoPort-NoArtifacts (and Invariant arms): excludes IDENTITY_COLS + artifact_cols.
    """
    if artifact_cols is None:
        artifact_cols = DEFAULT_ARTIFACT_COLS

    non_feature_cols = set(TARGET_COLS) | set(META_COLS)
    base_exclude = non_feature_cols | {"IPV4_SRC_ADDR", "IPV4_DST_ADDR", "DNS_QUERY_ID", "FTP_COMMAND_RET_CODE"}
    erm_all = [c for c in all_columns if c not in base_exclude]
    erm_noport = [c for c in all_columns if c not in non_feature_cols | set(IDENTITY_COLS)]
    clean = [c for c in erm_noport if c not in set(artifact_cols)]
    # ERM-PortBucket replaces raw ports with coarse IANA buckets (0, 1, 2)
    erm_portbucket = [c for c in erm_noport] + ["SRC_PORT_BUCKET", "DST_PORT_BUCKET"]

    return {
        "erm_all": erm_all,
        "erm_portbucket": erm_portbucket,
        "erm_noport": erm_noport,
        "clean": clean,
    }


def add_port_buckets(df):
    """Add coarse IANA port buckets (0: <1024, 1: 1024..49151, 2: >=49152)."""
    import numpy as np

    out = df.copy()
    for raw_col, bucket_col in [("L4_SRC_PORT", "SRC_PORT_BUCKET"), ("L4_DST_PORT", "DST_PORT_BUCKET")]:
        ports = out[raw_col].to_numpy(dtype=np.int64)
        out[bucket_col] = np.where(ports < 1024, 0, np.where(ports < 49152, 1, 2)).astype(np.float32)
    return out
