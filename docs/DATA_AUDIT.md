# Data Audit & Leakage Report (`docs/DATA_AUDIT.md`)

## 1. Dataset Inventory & Provenance
| Split / Dataset | Source | Rows | Purpose & Governance |
| :--- | :--- | ---: | :--- |
| **Train** (`data/splits/train.csv`) | Banking77 train (85% stratified after dedup) | 8,454 | Only set used to fit vectorizers, vocabularies, and model weights. |
| **Validation** (`data/splits/val.csv`) | Remaining 15% Banking77 train (1,492) + 100 CLINC150 `oos_val` | 1,592 | Model selection, early stopping, temperature scaling $T$, and Bayes-risk threshold tuning. |
| **Frozen Test** (`data/frozen_test.csv`) | 3,080 Banking77 test + 300 CLINC150 `oos_test` | 3,380 | SHA-256 verified (`6f0c377f...`). Scored once per final system at `v1-freeze`. |
| **Field Sample A** (`data/field_a.csv`) | 12 CLINC150 banking/card intents mapped to queues | 360 | Never trained or tuned on. Measures cross-dataset wording shift (Client Claim #3). |
| **Field Sample B** (`data/field_b.csv`) | 40 Indian digital bank messages (incl. UPI, ₹, KYC, Hinglish) | 40 | Never trained or tuned on. Double-labeled independently (`label_1`, `label_2`); **Cohen's $\kappa = 1.00$** (40/40 agreement). |

> **Data Cleaning Note on Field Sample B:** Rows `B39` and `B40` (non-banking restaurant/weather queries) were normalized from `HUMAN` to `OUT_OF_SCOPE` in `label_1`, `label_2`, and `queue` to match `client/accept.py`'s gold-label schema (`QUEUES + ["OUT_OF_SCOPE"]`).

## 2. Deduplication & Leak Check Verification (R1)
- Raw Banking77 train contains **10,003** rows across 77 intents (ranging from **35 to 187** examples/intent, median 127 — a 5.3x class skew across intents and 4.0x across queues: `CHARGES` 2,560 vs. `CASH` 644).
- Using the exact normalization function from `client/accept.py` (lowercase, strip non-alphanumeric, collapse whitespace), **57 rows** were removed prior to splitting (internal exact-normalized duplicates and texts overlapping `frozen_test.csv` or `field_a.csv`).
- Remaining **9,946** unique rows were stratified by 77 intents (85/15, `seed=42`) into **8,454 train** and **1,492 in-domain val**, then concatenated with 100 `oos_val` rows (**1,592 total val**).
- **Automated Gate (`python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv`):**
  - Validation rows in training: **0 (PASS)**
  - `field_a.csv` rows in training: **0 (PASS)**
  - `field_b.csv` rows in training: **0 (PASS)**
  - Repeated texts inside training: **0**
  - Training texts in `frozen_test.csv`: **0**

## 3. Research-Backed Structural Risks
1. **Queue Size Imbalance (Casanueva et al., 2020):** `CARDS` folds 21 intents while `CASH` folds 5 intents and `FRAUD` folds 6 intents. A uniform maximally uncertain 77-intent distribution sums to $P(\text{CARDS}) = 21/77 = 27.3\%$ vs. $P(\text{CASH}) = 5/77 = 6.5\%$, biasing naive queue-level probability cutoffs. Our Stage 4 pipeline uses **77-intent normalized Shannon entropy** $H_{\text{norm}}(p_{77})$ before queue summation to eliminate this bias.
2. **Label Noise Ceiling (Ying & Thomas, 2022):** ~14% (>1,400/10,003) of Banking77 training utterances exhibit label noise or multi-intent ambiguity, particularly across `FRAUD` / `CHARGES` / `CARDS` boundaries (e.g., `card_payment_not_recognised` vs. `extra_charge_on_statement` vs. `declined_card_payment`). Frozen test labels remain untouched, establishing a realistic precision ceiling.
3. **OOS Overconfidence (Larson et al., 2019):** Even strong classifiers achieve <60% OOS recall under naive thresholding; our system requires $\ge 90\%$ OOS recall ($\le 30/300$ auto-routed), making temperature calibration + entropy gating essential.
4. **Domain & Locale Shift:** Banking77 reflects UK/European fintech terminology (*pounds, contactless, direct debit, top-up*), whereas Field Sample B includes Indian banking terms (*UPI, ₹, KYC, passcode, Hinglish*).
