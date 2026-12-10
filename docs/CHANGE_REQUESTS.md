# Client Wish List — Intent Taxonomy Change Requests (`docs/CHANGE_REQUESTS.md`)

> **Governance Note:** Per the client's letter, all model evaluations and frozen-test scores remain strictly against the **unmodified official map (`client/intent_to_queue.csv`)** until the bank's operations lead approves these change requests.

Evidence below is derived from validation cross-queue confusion counts (`results/val/confusion_summary.json`) and our 30-row error audit (`docs/ERROR_SHEET.csv`), corroborated by Ying & Thomas (2022) on Banking77 label overlap.

---

## CR-01: Clarify & Split Boundary Between `CHARGES` and `FRAUD` for Unrecognized/Extra Charges
- **Affected Intents:** `extra_charge_on_statement` (`CHARGES`) $\leftrightarrow$ `card_payment_not_recognised` (`FRAUD`), `direct_debit_payment_not_recognised` (`FRAUD`).
- **Validation Evidence:** `CHARGES -> FRAUD` (2 confusions) and `card_payment_not_recognised (FRAUD) -> CHARGES` (2 confusions), plus `extra_charge_on_statement (CHARGES) -> FRAUD` (2 confusions).
- **Operational Impact:** Customers frequently phrase unauthorized transactions as *"Why is there an extra charge on my statement?"* Without CRM transaction metadata, misrouting a fraud claim to `CHARGES` incurs the **Rs 2,000** live-card penalty.
- **Proposed Change:** Add an operational sub-rule or split `extra_charge_on_statement` into *known-merchant fee dispute* (`CHARGES`) vs. *unknown-merchant unrecognized charge* (`FRAUD`), or retain our `fraud_safety_veto` (`p_FRAUD >= 0.006 -> HUMAN`) for priority fraud-desk triage.

## CR-02: Re-evaluate `declined_card_payment` and `reverted_card_payment?` Across `CARDS` vs. `CHARGES`
- **Affected Intents:** `declined_card_payment` (`CARDS`), `supported_cards_and_currencies` (`CARDS`), `reverted_card_payment?` (`CHARGES`).
- **Validation Evidence:** `CARDS -> CHARGES` is the **#1 cross-queue confusion pair (6 validation errors)** and `CHARGES -> CARDS` is **#2 (4 validation errors)** — together accounting for **10 cross-queue confusions**. Specifically, `declined_card_payment (CARDS) -> CHARGES` (3 errors) and `supported_cards_and_currencies (CARDS) -> CHARGES` (2 errors).
- **Proposed Change:** Clarify queue ownership for card-payment failures and currency/FX support: either move `reverted_card_payment?` to `CARDS` (alongside `declined_card_payment` and `pending_card_payment`) or create a shared "Card Payments & Disputes" routing tag.

## CR-03: Disambiguate `TOPUPS` vs. `TRANSFERS` for Funding-Method Failures
- **Affected Intents:** `top_up_by_bank_transfer_charge`, `pending_top_up` (`TOPUPS`) $\leftrightarrow$ `pending_transfer`, `failed_transfer` (`TRANSFERS`), and `verify_source_of_funds` (`ACCOUNT`) $\to$ `TOPUPS` (2 errors).
- **Validation Evidence:** `TOPUPS -> TRANSFERS` is tied for **#2 cross-queue confusion (4 validation errors)**, plus `TRANSFERS -> TOPUPS` (2 errors) and `ACCOUNT -> TOPUPS` (2 errors).
- **Operational Impact:** In Indian digital banking (observed in Field Sample B row `B29`: *"Maine bank transfer se wallet top-up kiya, lekin balance update nahi hua"*), customers describe topping up a travel card *via* bank transfer/UPI, blending keywords from both queues.
- **Proposed Change:** Define explicit routing priority: *"Funding your own prepaid/travel card via bank transfer/UPI belongs to `TOPUPS`; sending money to another person/account belongs to `TRANSFERS`."*

## CR-04: Add Indian Digital Banking Intents Post-Pilot (UPI, IMPS/NEFT, KYC, Hinglish)
- **Evidence:** Field Sample B (`data/field_b.csv`, 40 real Indian digital banking messages) showed **0% misroutes** and **0/6 fraud misses**, but automation dropped from **75.6%** (Val) to **60.0%** (Field B) because Hinglish (`B03`, `B22`, `B29`) and India-specific workflows (UPI, KYC, OTP) trigger high-entropy `HUMAN` deferral.
- **Proposed Change:** Collect 1,000+ human-verified production Indian support tickets during shadow pilot to fine-tune the vocabulary and add India-specific intents (e.g., `upi_transfer_pending`, `kyc_verification_pending`, `otp_unauthorized_alert`).
