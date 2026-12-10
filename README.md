# Build 3 — Support Inbox Triage (`Phish_and_Chips`)

Auto-triage system for an Indian digital bank (~40,000 support messages/week), routing each incoming message to one of **7 operational queues** (`FRAUD`, `CARDS`, `CHARGES`, `TRANSFERS`, `TOPUPS`, `ACCOUNT`, `CASH`) or deferring to **`HUMAN`** under the bank's five frozen-test acceptance terms.

---

## Team Roles & Ownership

| Role | Member | Primary Ownership |
| :--- | :--- | :--- |
| **Role 1 — Data & Evaluation Lead** | **Adwin** | `src/common.py`, `src/keyword_router.py`, `data/splits/`, `docs/DATA_AUDIT.md`, official `v1-freeze` frozen-test runs |
| **Role 2 — Baseline & Operating-Point Lead** | **Ksiting** | `src/baseline.py`, `src/calibration.py`, `configs/operating_point.json`, `results/val/tradeoff_chart.png`, `docs/DECISIONS.md` |
| **Role 3 — Neural Model Lead** | **Om** | `src/neural.py`, `src/ablation_negonly.py`, `src/run_pipeline.py`, `models/neural.pt`, `results/val/neural_loss_curve.png` |
| **Role 4 — Product & Field Lead** | **Pritam** | `src/predict.py`, `src/error_analysis.py`, `data/field_b.csv`, `docs/PRD.md`, `docs/ERROR_SHEET.csv`, `docs/CHANGE_REQUESTS.md`, `tests/test_triage.py` |

See [`docs/GIT_COMMIT_PLAN.md`](docs/GIT_COMMIT_PLAN.md) for the complete file-by-file PR & review plan.

---

## Repository Structure

```text
Phish_and_Chips/
├── client/          # Official bank files (NEVER EDITED)
├── configs/         # Locked per-model operating points (operating_point.json)
├── data/
│   └── splits/      # Fixed, leak-checked train/val splits
├── docs/            # PRD, Data Audit, Decisions, Error Sheet, Change Requests, Contributions
├── models/          # Saved production artifacts (baseline.joblib, neural.pt, vocab.json)
├── results/
│   ├── val/         # Validation scores, ablations, loss & trade-off charts
│   ├── field/       # Field Sample A & B before/after scores & agreement
│   └── final/       # Official frozen-test outputs at v1-freeze
├── src/             # Triage pipeline, models, calibration & production CLI
├── tests/           # Smoke & guardrail tests
├── ai/              # Significant AI chat logs (with kept/rejected summary)
└── video/           # Main video (8–10 min) & top-up video (~3 min)
```

---

## First-Time Setup

```bash
git clone https://github.com/OmRohamare/Phish_and_Chips.git
cd Phish_and_Chips
pip install -r requirements.txt
python client/build_data.py
```

---

## Neural Model & Pre-Declared Early-Stopping Rule (R3)

- **Architecture (`src/neural.py`):** 3-seed ensemble of from-scratch PyTorch `nn.EmbeddingBag(V, d=128, mode="mean")` -> `Dropout(0.3)` -> `Linear(128, 77)` using a custom stopword-keeping tokenizer (expanding contractions such as `isn't`/`don't` to also emit `"not"`). Saved cleanly without pickle to `models/neural.pt` and `models/vocab.json`.
- **Pre-Declared Early-Stopping Rule:**
  > *"Checkpoint weights at the epoch with strictly lowest validation cross-entropy loss (`data/splits/val.csv` in-domain). Terminate training after `patience = 5` consecutive epochs with no improvement >= 1e-4 (maximum 60 epochs, Adam `lr=3e-3`, `weight_decay=1e-6`, batch size 64)."*
- **Validation Loss Log & Curves:** Logged every epoch in `results/val/neural_loss_log.csv` and plotted in `results/val/neural_loss_curve.png`.
- **Validation Performance (`data/splits/val.csv`, n=1,592):**
  - Stage 3 flat threshold (`results/val/neural_before.json`): **Rs 3,588 / 1,000** (0/119 fraud missed, 6/100 OOS auto, 0.8% misroutes, 72.0% auto — ALL PASS).
  - Stage 4 calibrated cascade (`results/val/neural.json`): **Rs 3,327 / 1,000** (0/119 fraud missed, 10/100 OOS auto, 1.3% misroutes, 75.6% auto — ALL PASS, **-Rs 261/1,000**).
- **Validation-Only Stopword/Negation Ablation (`src/ablation_negonly.py`, `results/ablation_negonly.txt`):** Keeping all stopwords (`0.8923 +/- 0.0040` val intent acc) outperforms dropping stopwords except negations (`0.8555 +/- 0.0054`) and dropping all stopwords (`0.8474 +/- 0.0058`).

---

## Git Workflow (Contribution Rules)
1. Always branch from `main`: `git checkout -b feat/<your-feature>`
2. Commit under your own GitHub account (`Co-authored-by:` for pair work).
3. Open a Pull Request stating **"what changed and which validation number moved"**.
4. Have a named teammate review and merge (no self-merges).
5. Update `docs/CONTRIBUTIONS.md` with your PR numbers and defended metric.
