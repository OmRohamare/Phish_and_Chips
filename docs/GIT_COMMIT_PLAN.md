# Git Commit & PR Ownership Plan — Build 3: Support Inbox Triage

File-by-file Git commit and Pull Request ownership map for the 4-person squad, aligned with the 4 roles on Brief p. 14 (`build3-support-inbox-triage`).

| Role | Member | Primary Decision Owned |
| :--- | :--- | :--- |
| **Role 1 — Data & Evaluation Lead** | **Adwin** | What counts as a fair, leak-free test & official `v1-freeze` runs |
| **Role 2 — Baseline & Operating-Point Lead** | **Ksiting** | Classical baseline, temperature calibration, 77-intent entropy gate & 0.6% fraud veto |
| **Role 3 — Neural Model Lead** | **Om** | PyTorch `nn.EmbeddingBag` architecture, pre-declared stopping rule & model choice |
| **Role 4 — Product & Field Lead** | **Pritam** | Whether to ship (in rupees & risk), Field Sample B, 30-error audit & production CLI |

---

## 1. Role 1 — Adwin (Data & Evaluation Lead)

### PR #1 (`feat/data-splits-and-keyword`) — Reviewed by Pritam
- **Repo & Bank Starter (`client/` never edited):**
  - `.gitignore`
  - `requirements.txt`
  - `src/__init__.py`
  - `client/README.md`
  - `client/accept.py`
  - `client/build_data.py`
  - `client/field_a_map.csv`
  - `client/intent_to_queue.csv`
  - `client/keyword_rules.csv`
  - `client/queues.md`
- **Data & Checksums:**
  - `data/frozen_test.csv`
  - `data/field_a.csv`
  - `data/oos_train.csv`
  - `data/oos_val.csv`
  - `data/checksums.sha256`
  - `data/splits/train.csv`
  - `data/splits/val.csv`
- **Code:**
  - `src/common.py`
  - `src/keyword_router.py`
- **Results & Docs:**
  - `results/val/keyword.csv`
  - `results/val/keyword.json`
  - `results/field/field_a_keyword.csv`
  - `results/field/field_a_keyword.json`
  - `docs/DATA_AUDIT.md`

### PR #6 (`release/v1-freeze-frozen-test`) — Reviewed by Ksiting *(Final PR before `v1-freeze`)*
- `results/final/keyword.csv`, `results/final/keyword.json`
- `results/final/baseline.csv`, `results/final/baseline.json`
- `results/final/neural.csv`, `results/final/neural.json`
- `results/test_runs.log`
- Final frozen-test verdict table in `README.md`
- Create and push tag: `git tag v1-freeze && git push origin main --tags`

---

## 2. Role 2 — Ksiting (Baseline & Operating-Point Lead)

### PR #2 (`feat/baseline-and-calibration`) — Reviewed by Adwin
- **Code:**
  - `src/baseline.py`
  - `src/calibration.py`
- **Saved Artifacts & Config:**
  - `models/baseline.joblib`
  - `configs/operating_point.json`
- **Validation, Ablations & Trade-Off Chart:**
  - `results/val/baseline.csv`
  - `results/val/baseline.json`
  - `results/val/ablations.json`
  - `results/val/val_probs.npz`
  - `results/val/tradeoff_chart.png`
- **Baseline Field Scores:**
  - `results/field/field_a_baseline.csv`
  - `results/field/field_a_baseline.json`
  - `results/field/field_b_baseline.csv`
  - `results/field/field_b_baseline.json`
- **Docs:**
  - `docs/DECISIONS.md` *(include `Co-authored-by:` with Om & Pritam for Stage 4 updates)*

---

## 3. Role 3 — Om (Neural Model Lead)

### PR #3 (`feat/neural-model-and-loss-curves`) — Reviewed by Ksiting
- **Code:**
  - `src/neural.py`
  - `src/ablation_negonly.py`
  - `src/run_pipeline.py`
- **Saved Model Artifacts:**
  - `models/neural.pt`
  - `models/vocab.json`
- **Loss Logs, Curves & Neural Validation Scores:**
  - `results/val/neural_loss_log.csv`
  - `results/val/neural_loss_curve.png`
  - `results/val/neural_before.csv`
  - `results/val/neural_before.json`
  - `results/val/neural.csv`
  - `results/val/neural.json`
  - `results/ablation_negonly.txt`
- **Docs:**
  - Pre-declared early-stopping rule & neural summary section in `README.md`

---

## 4. Role 4 — Pritam (Product & Field Lead)

### PR #4 (`feat/prd-field-b-and-error-analysis`) — Reviewed by Om
- **Product & Field Docs:**
  - `docs/PRD.md`
  - `docs/ERROR_SHEET.csv`
  - `docs/CHANGE_REQUESTS.md`
  - `docs/FEEDBACK_LOG.md`
  - `docs/PRESENTATION_TRANSCRIPT_STE100.pdf` *(optional presentation support)*
- **Field Sample B & Before/After Files:**
  - `data/field_b.csv`
  - `results/field/field_b_agreement.json`
  - `results/field/field_b_keyword.csv`
  - `results/field/field_b_keyword.json`
  - `results/field/field_a_before.csv`
  - `results/field/field_a_before.json`
  - `results/field/field_a_after.csv`
  - `results/field/field_a_after.json`
  - `results/field/field_b_before.csv`
  - `results/field/field_b_before.json`
  - `results/field/field_b_after.csv`
  - `results/field/field_b_after.json`
- **Error Analysis Code & Confusion Summary:**
  - `src/error_analysis.py`
  - `results/val/confusion_summary.json`

### PR #5 (`feat/predict-cli-tests-and-cost-chart`) — Reviewed by Adwin
- **CLI & Smoke Tests:**
  - `src/predict.py`
  - `tests/test_triage.py`
- **Cost Chart & Final Docs:**
  - `results/final/cost_breakdown.png`
  - `docs/CONTRIBUTIONS.md`
  - `README.md` *(Quickstart, Field B agreement, 3 client claims, known limitations)*

---

## Recommended Merge Order on `main`

1. **PR #1 (Adwin)** — reviewed & merged by **Pritam**
2. **PR #2 (Ksiting)** — reviewed & merged by **Adwin**
3. **PR #3 (Om)** — reviewed & merged by **Ksiting**
4. **PR #4 (Pritam)** — reviewed & merged by **Om**
5. **PR #5 (Pritam)** — reviewed & merged by **Adwin**
6. **PR #6 (Adwin)** — runs `client/accept.py test` once per system on clean `main`, reviewed & merged by **Ksiting**, then tags `v1-freeze`

## Contribution Rules Checklist
- Commit under your own GitHub account (no self-merges).
- State **"what changed and which validation number moved"** in every PR description.
- Use `Co-authored-by:` trailers for any paired work.
- Update `docs/CONTRIBUTIONS.md` with each member's GitHub handle, PR numbers, decisions owned, and defended number.
