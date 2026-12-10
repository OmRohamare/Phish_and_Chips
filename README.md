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


