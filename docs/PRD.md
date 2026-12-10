# Product Requirements Document — Support Inbox Auto-Triage (TRIAGE)

**Client:** Head of Customer Operations, Indian Digital Bank (~40,000 support messages/week)
**Team:** Freshworks Applied ML Squad
**Target:** Production-ready auto-triage CLI proved against the bank's 5 frozen-test acceptance terms at `v1-freeze`.

---

## T — Task
For every incoming customer support message, route it automatically to one of **7 operational queues** (`FRAUD`, `CARDS`, `CHARGES`, `TRANSFERS`, `TOPUPS`, `ACCOUNT`, `CASH`) or defer it to a human triage agent (`HUMAN`), returning a calibrated confidence score, fraud probability, reason code, and top-3 intents for agent context.

## R — Risk (Asymmetric Cost Model)
The bank pays for mistakes in three distinct currencies:
- **Rs 12** — Human triage deferral (`HUMAN`): fully recoverable, deterministic operational cost (baseline all-human cost = **Rs 12,000 / 1,000 messages**).
- **Rs 40** — Auto-routed misroute to wrong non-fraud queue (including out-of-scope messages auto-routed): recoverable via agent re-routing, causes customer delay.
- **+ Rs 2,000** — Fraud message auto-routed to any non-fraud queue: **unrecoverable high-severity harm** because the fraud desk is the only team that can freeze a live card within minutes.

**Bayes-Optimal Asymmetric Boundary:**
For any non-fraud queue $q \neq \text{FRAUD}$, expected cost is $E[\text{Cost}(q \mid x)] = 40(1 - p_q) + 2000 \cdot p_{\text{FRAUD}}$. Even at $p_{\text{FRAUD}} = 0.006$ (0.6%), the expected fraud penalty alone equals **Rs 12**, making `HUMAN` strictly cheaper than auto-routing to any non-fraud queue.

## I — Inputs & Missing Context
- **Training/Validation:** Banking77 train (10,003 messages, 77 intents, 35–187 examples/intent) mapped via unmodified `client/intent_to_queue.csv`, plus 100 CLINC150 `oos_val` messages in Validation.
- **Frozen Test:** `data/frozen_test.csv` (3,380 messages: 3,080 Banking77 test + 300 CLINC150 OOS, SHA-256 verified, scored once per system at `v1-freeze`).
- **Field Generalization:** `data/field_a.csv` (360 CLINC150 banking/card intents) and `data/field_b.csv` (40 Indian digital bank messages including UPI, ₹, KYC, and Hinglish, double-labeled with Cohen's $\kappa = 1.00$).
- **What is missing:** Live CRM/account state (frozen card status, declined transaction logs, courier status) and real historical bank tickets (unusable because past labels came from the faulty keyword router).

## A — Alternatives Considered (PROVE Eliminations)
1. **Bank's Keyword Router (`client/keyword_rules.csv`)** — Reference baseline; fails badly on fraud misses and misroutes.
2. **Direct 7-Queue TF-IDF + LR vs. 77-Intent Marginalization** — Eliminated 7-queue direct on Validation (higher cost & fraud miss).
3. **Class-Weighted (`balanced`) vs. Unweighted 77-Intent TF-IDF + LR** — Tested on Validation to check 35–187 prior skew.
4. **Stopwords Removed vs. Stopwords Kept (PyTorch `nn.EmbeddingBag`)** — Eliminated stopword removal on Validation (negations and function words carry critical fraud/intent cues).
5. **Single Flat Confidence Threshold vs. Calibrated Bayes-Risk Fraud Veto + 77-Intent Entropy Gate** — Eliminated flat threshold after Stage 4 30-error audit.

## G — Guardrails
1. **Stage 1 Lexical/OOV Guardrail:** Empty, whitespace-only, `<2` alphabetic characters, or 100% out-of-vocabulary inputs immediately return `HUMAN` (`confidence: 0.0`).
2. **Stage 2 Uncertainty/OOS Gate:** Normalized 77-intent Shannon entropy $H_{\text{norm}}(p_{77}) > \tau_H$ defers to `HUMAN` (`reason_code: high_entropy_oos`).
3. **Stage 3 Fraud Safety Veto:** If $p_{\text{FRAUD}} \ge \tau_{\text{fraud\_veto}}$ (`0.006`) but below $\tau_{\text{fraud\_route}}$, immediately defer to `HUMAN` (`reason_code: fraud_safety_veto`) for priority fraud review.
4. **Agent UX:** Every prediction returns `top_intents` (top-3 intents + probabilities) and `reason_code` so Freshdesk agents can prioritize `fraud_safety_veto` tickets ahead of generic OOS tickets.

## E — Evidence & Client Claims to Settle
- **First claim tested:** Claim #1 (*"~1 in 5 messages lands in the wrong queue"*) — settled on Day 1 by scoring `src/keyword_router.py` on Validation (`results/val/keyword.json`: **23.9% misroutes among auto-routed**, 40/119 fraud missed, Rs 60,477/1,000).
- **Claim #2** (*"Vendor quoted 93% accuracy on 77 intents"*): Settled via Casanueva et al. (2020) & Ying & Thomas (2022) + Validation/Frozen-test comparison (93% ignores 300 OOS messages and asymmetric Rs 2,000 fraud penalties).
- **Claim #3** (*"Our customers write the same way as the messages in your data"*): Settled by comparing Validation vs. `results/field/field_a_after.json` (CLINC shift) and `results/field/field_b_after.json` (Indian English/Hinglish/UPI shift).
- **Stop/Rollback Trigger:** If live fraud miss rate exceeds 1.67% (4/240) or misroute rate exceeds 3.0%, raise `tau_main` and lower `tau_H` immediately.
