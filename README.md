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

## Official Frozen-Test Verdict Table (`v1-freeze`, commit `f444d56`, clean tree)

Scored once per final system via unmodified `client/accept.py test` on `data/frozen_test.csv` (3,380 messages: 240 fraud, 300 OOS; SHA-256 verified). See `results/test_runs.log`, `results/final/*.json`, and `results/final/cost_breakdown.png`.

| System | Fraud Missed ($\le 4/240$) | OOS Auto-Routed ($\le 30/300$) | Misroutes of Auto ($\le 3\%$) | Auto-Routed ($\ge 70\%$) | Cost / 1,000 ($<\text{Rs }12,000$) | Overall Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All-Human Baseline** | 0 / 240 (PASS) | 0 / 300 (PASS) | 0.0% (PASS) | 0.0% (FAIL) | Rs 12,000 (FAIL) | **FAIL** |
| **System 1: Bank Keyword Rules** (`keyword`) | 84 / 240 (**FAIL**) | 9 / 300 (PASS) | 22.6% (**FAIL**) | 71.5% (PASS) | Rs 59,593 (**FAIL**) | **FAIL** |
| **System 2: TF-IDF + LR + Calibrated Cascade** (`baseline`) | **0 / 240 (PASS)** | **19 / 300 (PASS)** | **1.5% (PASS)** | **77.1% (PASS)** | **Rs 3,201 (PASS)** | **PASS (5/5) — Ship Candidate** |
| **System 3: PyTorch EmbeddingBag + Calibrated Cascade** (`neural`) | **0 / 240 (PASS)** | 34 / 300 (**FAIL**) | **1.8% (PASS)** | **75.2% (PASS)** | **Rs 3,523 (PASS)** | **FAIL (4/5 — OOS +4)** |

> **Ship Recommendation (Role 4):** Ship **System 2 (`baseline`: TF-IDF + LR + Calibrated Bayes-Risk Cascade)** at `v1-freeze`. It passes all 5 bank acceptance terms on the frozen test with **0/240 fraud missed**, **19/300 OOS**, and **Rs 3,201/1,000** (saving **Rs 8,799/1,000** vs. all-human triage and **Rs 56,392/1,000** vs. the bank's current keyword router). System 3 (`neural`) achieved 0/240 fraud missed and Rs 3,523/1,000, but missed the OOS cap by 4 messages (34/300 vs. 10/100 on validation — documented honestly under Known Limitations without re-tuning on frozen test).

---

## Neural Model & Pre-Declared Early Stopping Rule (R3)

- **Architecture (`src/neural.py`):** 3-seed ensemble of from-scratch PyTorch `nn.EmbeddingBag(V, d=128, mode="mean")` $\to$ `Dropout(0.3)` $\to$ `Linear(128, 77)` with custom stopword-keeping tokenizer (expanding contractions like `isn't`/`don't` to also emit `"not"`). Saved cleanly without pickle to `models/neural.pt` and `models/vocab.json`.
- **Pre-Declared Stopping Rule:**
  > *"Checkpoint weights at the epoch with strictly lowest validation cross-entropy loss (`data/splits/val.csv` in-domain). Terminate training after `patience = 5` consecutive epochs with no improvement $\ge 10^{-4}$ (maximum 60 epochs, Adam `lr=3e-3`, `weight_decay=1e-6`, batch size 64)."*
- **Artifacts:** Per-epoch training/validation loss log in `results/val/neural_loss_log.csv` and annotated curves in `results/val/neural_loss_curve.png`.
- **Validation-Only Stopword/Negation Ablation (`src/ablation_negonly.py`, `results/ablation_negonly.txt`):** Keeping all stopwords (`0.8923 ± 0.0040` val intent acc) outperforms dropping stopwords except negations (`0.8555 ± 0.0054`) and dropping all stopwords (`0.8474 ± 0.0058`).

---

## Stage 4 Controlled Change: Before vs. After (R5, R6, D6)

After auditing 30 validation misroutes (`docs/ERROR_SHEET.csv`), we made **one controlled change**: replacing the single flat confidence threshold (`route_flat`) with our **Calibrated Bayes-Risk Decision Cascade (`src/calibration.py`, `configs/operating_point.json`)** combining Temperature Scaling ($T$), 77-intent normalized Shannon Entropy OOS gating ($\tau_H$), and the Asymmetric Fraud Safety Veto ($p_{\text{FRAUD}} \ge 0.006 \to \text{HUMAN}$).

| Dataset | Stage 3 Before (Flat Threshold) | Stage 4 After (Calibrated Cascade) | Delta | Evidence Files |
| :--- | :--- | :--- | :--- | :--- |
| **Validation** (`1,592` msgs) | Rs 3,588/1,000 \| Auto 72.0% \| Fraud 0/119 \| OOS 6/100 | **Rs 3,327/1,000** \| Auto 75.6% \| Fraud 0/119 \| OOS 10/100 | **-Rs 261/1,000**, +3.6% auto | `results/val/neural_before.json` $\to$ `results/val/neural.json` |
| **Field Sample A** (`360` CLINC) | Rs 25,867/1,000 \| Auto 28.9% \| Fraud 3/90 | **Rs 25,089/1,000** \| Auto 37.2% \| Fraud 3/90 | **-Rs 778/1,000**, +8.3% auto | `results/field/field_a_before.json` $\to$ `results/field/field_a_after.json` |
| **Field Sample B** (`40` Indian) | Rs 5,700/1,000 \| Auto 52.5% \| Fraud 0/6 \| OOS 0/2 \| Mis 0.0% | **Rs 4,800/1,000** \| Auto 60.0% \| Fraud 0/6 \| OOS 0/2 \| Mis 0.0% | **-Rs 900/1,000**, +7.5% auto | `results/field/field_b_before.json` $\to$ `results/field/field_b_after.json` |

### Field Sample B Inter-Annotator Agreement (R6)
- **Dataset:** `data/field_b.csv` — 40 real Indian digital bank messages (UPI, ₹, KYC, OTP, Hinglish, and 2 OOS queries), independently double-labeled (`label_1`, `label_2`).
- **Agreement (`client/accept.py agree --file data/field_b.csv`, `results/field/field_b_agreement.json`):** **40 / 40 (100% raw agreement)**, **Cohen's $\kappa = 1.00$**.
- On Field Sample B, `baseline` achieved **Rs 6,400/1,000** (0/6 fraud missed, 0/2 OOS, 1 misroute, 55.0% auto) and `neural` achieved **Rs 4,800/1,000** (0/6 fraud missed, 0/2 OOS, **0.0% misroutes**, 60.0% auto), versus **Rs 158,200/1,000** for the bank's keyword router (`3/6` fraud missed).

---

## Answers to the Client's Three Claims

1. **Claim #1 (*"Our agents say about one message in five lands in the wrong queue"*):** **Confirmed — and slightly worse.** The bank's keyword router misroutes **23.9%** of auto-routed messages on Validation (`results/val/keyword.json`) and **22.6%** on Frozen Test (`results/final/keyword.json`), missing **84/240 fraud messages** (Rs 59,593/1,000).
2. **Claim #2 (*"A vendor quoted us 93% accuracy on 77 intents — can you beat that?"*):** **Refuted as the wrong metric.** Per Casanueva et al. (2020) and Ying & Thomas (2022), ~93% is an in-scope-only benchmark near the ~14% Banking77 label-noise ceiling; it ignores 300 OOS queries and the Rs 2,000 fraud penalty. Our calibrated 77-to-7 cascade achieves **98.5% precision among auto-routed messages**, **0/240 fraud misses**, and **Rs 3,201/1,000** on the frozen test.
3. **Claim #3 (*"Our customers write the same way as the messages in your data"*):** **Refuted.** Both Field Sample A (`results/field/field_a_baseline.json`: Rs 14,511/1,000, 32.8% auto; `field_a_after.json`: Rs 25,089/1,000, 37.2% auto) and Field Sample B (`field_b_after.json`: 60.0% auto on Indian English/UPI/Hinglish) show measurable wording shift compared to Banking77 Validation (75.6%–78.6% auto).

---

## Known Limitations (Stated Upfront)

1. **Small-Sample OOS Variance on Neural Model (Larson et al., 2019):** `neural` tuned to 10/100 (10.0%) OOS auto-routed on Validation drifted to 34/300 (11.3%) on Frozen Test, failing the $\le 30/300$ OOS term by 4 messages. Tightening the validation OOS safety buffer (e.g., $\le 6/100$) or adding an explicit `oos_train` 78th class is planned for `v2-improved`.
2. **Domain & Locale Shift (UK vs. Indian Banking):** Banking77 uses UK/European phrasing (*pounds, contactless, direct debit*), causing automation to drop on US/CLINC phrasing (Field A: 32.8%–37.2%) and Indian banking/Hinglish phrasing (Field B: 55.0%–60.0%). Safe deferral to `HUMAN` preserves 0/6 fraud misses on Field B, but domain adaptation on real Indian tickets is required post-pilot.
3. **Label Noise Ceiling (Ying & Thomas, 2022):** ~14% of Banking77 training labels exhibit overlap or annotation noise (especially `CARDS`/`CHARGES`/`FRAUD`); see `docs/CHANGE_REQUESTS.md`.
4. **Static Text-Only Context:** The router has no access to CRM/account state (frozen card status, recent declines, courier tracking).
5. **Multi-Intent & Compositional Negation Limits:** Mean-pooled word embeddings cannot compose complex syntax (*"my card isn't stolen, just delayed"*); the `fraud_safety_veto` ensures ambiguous fraud-adjacent tickets escalate safely to `HUMAN` rather than a non-fraud queue.

---

## Videos & Chapter Timestamps (R9 / R10)

- **Main Video (`video/main.mp4`, 8–10 min):** *(Record and commit before final presentation)*
  - `00:00` — Role 1: Problem framing, leak-free splits & data audit
  - `02:15` — Role 2: Classical baseline, ablations & calibrated Bayes-risk trade-off chart
  - `04:30` — Role 3: PyTorch EmbeddingBag model, stopping rule & loss curves
  - `06:45` — Role 4: Field Samples A & B, 30-error audit, live CLI demo & ship decision
- **Top-Up Video (`video/topup.mp4`, ~3 min):** *(Record by Sun 13 Dec covering Stage 4 calibrated cascade before/after commits)*

---

## References
- Casanueva et al. (2020), *Efficient Intent Detection with Dual Sentence Encoders*, NLP4ConvAI (Banking77, CC BY 4.0).
- Larson et al. (2019), *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction*, EMNLP (CLINC150, CC BY 3.0).
- Ying & Thomas (2022), *Label Errors in BANKING77*, ACL Workshop on Insights from Negative Results in NLP.
