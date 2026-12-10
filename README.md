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

## Git Workflow (Contribution Rules)
1. Always branch from `main`: `git checkout -b feat/<your-feature>`
2. Commit under your own GitHub account (`Co-authored-by:` for pair work).
3. Open a Pull Request stating **"what changed and which validation number moved"**.
4. Have a named teammate review and merge (no self-merges).
5. Update `docs/CONTRIBUTIONS.md` with your PR numbers and defended metric.
