# Build 3 — Support Inbox Triage (`v1-freeze`)

Production-ready auto-triage engine for an Indian digital bank (~40,000 support messages/week), routing incoming messages across **7 operational queues** (`FRAUD`, `CARDS`, `CHARGES`, `TRANSFERS`, `TOPUPS`, `ACCOUNT`, `CASH`) or deferring to **`HUMAN`** under an asymmetric cost model (Rs 12 human, Rs 40 misroute, **+Rs 2,000** fraud misroute).

---

## Quickstart (Clone-and-Run in < 5 Minutes)

```bash
pip install -r requirements.txt

# D1–D3: Zero-retraining production CLI (loads committed models/ + configs/operating_point.json)
python -m src.predict --text "There's a payment on my card I don't recognise."
python -m src.predict --text ""
python -m src.predict --text "asdfghjkl 12345 ???"
python -m src.predict --model baseline --text "My card was stolen yesterday"

# D4: Print frozen-test audit trail
cat results/test_runs.log

# D5: One-command regeneration of validation threshold trade-off chart
python -m src.calibration --plot-tradeoff

# R1: Verify zero data leakage
python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv

# R6: Verify Field Sample B inter-annotator agreement
python client/accept.py agree --file data/field_b.csv

# Smoke tests (guardrails, fraud safety veto, CLI JSON contract)
pytest -v tests/test_triage.py
```

To retrain all models, regenerate charts, and re-run validation/field scoring from scratch (after running `python client/build_data.py`):
```bash
python src/run_pipeline.py
```

---

## Official Frozen-Test Verdict Table (`v1-freeze`)

Scored on a clean tree at pre-merge commit `f444d56`, whose `src/` and `models/` are byte-identical to `main` at `31be6ba`.

Scored once per final system via unmodified `client/accept.py test` on `data/frozen_test.csv` (3,380 messages: 240 fraud, 300 OOS; SHA-256 verified). See `results/test_runs.log`, `results/final/*.json`, and `results/final/cost_breakdown.png`.

| System | Fraud Missed ($\le 4/240$) | OOS Auto-Routed ($\le 30/300$) | Misroutes of Auto ($\le 3\%$) | Auto-Routed ($\ge 70\%$) | Cost / 1,000 ($<\text{Rs }12,000$) | Overall Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All-Human Baseline** | 0 / 240 (PASS) | 0 / 300 (PASS) | 0.0% (PASS) | 0.0% (FAIL) | Rs 12,000 (FAIL) | **FAIL** |
| **System 1: Bank Keyword Rules** (`keyword`) | 84 / 240 (**FAIL**) | 9 / 300 (PASS) | 22.6% (**FAIL**) | 71.5% (PASS) | Rs 59,593 (**FAIL**) | **FAIL** |
| **System 2: TF-IDF + LR + Calibrated Cascade** (`baseline`) | **0 / 240 (PASS)** | **19 / 300 (PASS)** | **1.5% (PASS)** | **77.1% (PASS)** | **Rs 3,201 (PASS)** | **PASS (5/5) — Ship Candidate** |
| **System 3: PyTorch EmbeddingBag + Calibrated Cascade** (`neural`) | **0 / 240 (PASS)** | 34 / 300 (**FAIL**) | **1.8% (PASS)** | **75.2% (PASS)** | **Rs 3,523 (PASS)** | **FAIL (4/5 — OOS +4)** |

> **Ship Recommendation (Role 4):** Ship **System 2 (`baseline`: TF-IDF + LR + Calibrated Bayes-Risk Cascade)** at `v1-freeze`. It passes all 5 bank acceptance terms on the frozen test with **0/240 fraud missed**, **19/300 OOS**, and **Rs 3,201/1,000** (saving **Rs 8,799/1,000** vs. all-human triage and **Rs 56,392/1,000** vs. the bank's current keyword router). System 3 (`neural`) achieved 0/240 fraud missed and Rs 3,523/1,000, but missed the OOS cap by 4 messages (34/300 vs. 10/100 on validation — documented honestly under Known Limitations without re-tuning on frozen test).

---
