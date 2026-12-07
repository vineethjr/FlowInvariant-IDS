# Phase 1: Real Dataset Inspection Report

All numbers below were computed directly from the local CSV files using `duckdb`.

## NF-ToN-IoT-v2.csv (2552.50 MB)
- **Total Rows:** 16,940,496
- **Total Columns:** 45
- **Columns with NULLs:** `None`

### Binary Label Distribution
| Label | Count | Percentage |
|---|---:|---:|
| 0 | 6,099,469 | 36.01% |
| 1 | 10,841,027 | 63.99% |

### Attack Category Distribution
| Attack | Count | Percentage |
|---|---:|---:|
| Benign | 6,099,469 | 36.01% |
| scanning | 3,781,419 | 22.32% |
| xss | 2,455,020 | 14.49% |
| ddos | 2,026,234 | 11.96% |
| password | 1,153,323 | 6.81% |
| dos | 712,609 | 4.21% |
| injection | 684,465 | 4.04% |
| backdoor | 16,809 | 0.10% |
| mitm | 7,723 | 0.05% |
| ransomware | 3,425 | 0.02% |

## NF-BoT-IoT-v2.csv (5767.15 MB)
- **Total Rows:** 37,763,497
- **Total Columns:** 45
- **Columns with NULLs:** `None`

### Binary Label Distribution
| Label | Count | Percentage |
|---|---:|---:|
| 0 | 135,037 | 0.36% |
| 1 | 37,628,460 | 99.64% |

### Attack Category Distribution
| Attack | Count | Percentage |
|---|---:|---:|
| DDoS | 18,331,847 | 48.54% |
| DoS | 16,673,183 | 44.15% |
| Reconnaissance | 2,620,999 | 6.94% |
| Benign | 135,037 | 0.36% |
| Theft | 2,431 | 0.01% |

## NF-UNSW-NB15-v2.csv (421.40 MB)
- **Total Rows:** 2,390,275
- **Total Columns:** 45
- **Columns with NULLs:** `None`

### Binary Label Distribution
| Label | Count | Percentage |
|---|---:|---:|
| 0 | 2,295,222 | 96.02% |
| 1 | 95,053 | 3.98% |

### Attack Category Distribution
| Attack | Count | Percentage |
|---|---:|---:|
| Benign | 2,295,222 | 96.02% |
| Exploits | 31,551 | 1.32% |
| Fuzzers | 22,310 | 0.93% |
| Generic | 16,560 | 0.69% |
| Reconnaissance | 12,779 | 0.53% |
| DoS | 5,794 | 0.24% |
| Analysis | 2,299 | 0.10% |
| Backdoor | 2,169 | 0.09% |
| Shellcode | 1,427 | 0.06% |
| Worms | 164 | 0.01% |

---

## Deduplication Report (Feature-Space Near-Duplicate Removal)

Duplicates removed across all 37 non-identity flow features + `Label` (collapsing flood copies that only vary by random source port/IP).

| Dataset | Raw Rows | Deduplicated Rows | Removed (%) | Unique Src IPs | Dedup Benign (0) | Dedup Attack (1) | Parquet Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| NF-ToN-IoT-v2 | 16,940,496 | 1,042,057 | 15,898,439 (93.85%) | 22,040 | 279,349 (26.81%) | 762,708 (73.19%) | 27.27 MB |
| NF-BoT-IoT-v2 | 37,763,497 | 95,718 | 37,667,779 (99.75%) | 20 | 15,569 (16.27%) | 80,149 (83.73%) | 2.42 MB |
| NF-UNSW-NB15-v2 | 2,390,275 | 104,029 | 2,286,246 (95.65%) | 40 | 68,991 (66.32%) | 35,038 (33.68%) | 4.09 MB |
