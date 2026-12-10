"""Stage 4 Error Analysis & Client Wish-List Engine (R5).

Samples 30 real validation misroutes (all fraud misses first, OOS false accepts,
and highest-confidence cross-queue misroutes) from Stage 3 flat-threshold predictions,
tags root causes, writes docs/ERROR_SHEET.csv, and computes cross-queue confusion counts.
"""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

from src.common import ROOT, QUEUES, FRAUD_IDX, queue_probs
from src.calibration import normalized_entropy


def classify_root_cause(true_q: str, pred_q: str, true_intent: str, text: str,
                        p_fraud: float, entropy: float) -> tuple:
    t = text.lower()
    if true_q == "OUT_OF_SCOPE":
        return (
            "OOS_OVERCONFIDENT",
            "Apply temperature scaling + 77-intent Shannon entropy gate (tau_H) to defer diffuse OOS inputs to HUMAN.",
        )
    if true_q == "FRAUD" and pred_q != "FRAUD":
        return (
            "FRAUD_MISSED",
            "Add asymmetric Bayes-risk Fraud Safety Veto (p_FRAUD >= tau_fraud_veto -> HUMAN) so live cards never wait in non-fraud queues.",
        )
    if (true_q, pred_q) in {("CHARGES", "FRAUD"), ("FRAUD", "CHARGES"), ("CARDS", "CHARGES"), ("CHARGES", "CARDS")}:
        return (
            "QUEUE_BOUNDARY_AMBIGUITY",
            "Raise Change Request to clarify FRAUD/CHARGES/CARDS boundary; apply fraud safety veto when p_FRAUD is non-trivial.",
        )
    if any(w in t for w in ("atm", "cash", "withdraw", "transfer", "top up", "top-up", "refund", "fee", "charge")):
        return (
            "LABEL_NOISE_OR_MULTI_INTENT",
            "Multi-intent or Ying & Thomas noisy Banking77 label; calibrate probabilities and defer borderline entropy cases to HUMAN.",
        )
    return (
        "LEXICAL_OOV_OR_WORDING",
        "Unseen phrasing/wording shift; defer high-entropy predictions to HUMAN via calibrated entropy gate.",
    )


def generate_error_sheet(val_gold_df: pd.DataFrame, val_in_df: pd.DataFrame,
                         P77_all: np.ndarray, flat_routes: np.ndarray, intents: list,
                         out_csv: Path = ROOT / "docs" / "ERROR_SHEET.csv",
                         confusion_json: Path = ROOT / "results" / "val" / "confusion_summary.json"):
    """Build 30-row docs/ERROR_SHEET.csv from Stage 3 validation misroutes."""
    Q = queue_probs(P77_all, intents)
    H = normalized_entropy(P77_all)
    p_fraud = Q[:, FRAUD_IDX]
    conf = Q.max(axis=1)

    # Map id -> true_intent
    id_to_intent = dict(zip(val_in_df["id"], val_in_df["category"]))

    # Collect all auto-routed misroutes first, then top borderline errors if < 30
    fraud_errs, oos_errs, cross_errs, borderline_errs = [], [], [], []
    for i, row in val_gold_df.reset_index(drop=True).iterrows():
        pred_q = QUEUES[flat_routes[i]] if flat_routes[i] >= 0 else "HUMAN"
        true_q = row["queue"]
        true_intent = id_to_intent.get(row["id"], "OUT_OF_SCOPE")
        argmax_q = QUEUES[int(Q[i].argmax())]

        if pred_q != "HUMAN" and pred_q != true_q:
            rc, fix = classify_root_cause(true_q, pred_q, true_intent, row["text"], float(p_fraud[i]), float(H[i]))
            rec = dict(
                id=row["id"],
                text=row["text"],
                true_intent=true_intent,
                true_queue=true_q,
                pred_queue=pred_q,
                confidence=round(float(conf[i]), 4),
                p_fraud=round(float(p_fraud[i]), 4),
                entropy=round(float(H[i]), 4),
                error_type=(
                    "FRAUD_MISS" if true_q == "FRAUD"
                    else "OOS_FALSE_ACCEPT" if true_q == "OUT_OF_SCOPE"
                    else "CROSS_QUEUE_MISROUTE"
                ),
                root_cause_tag=rc,
                proposed_fix=fix,
            )
            if true_q == "FRAUD":
                fraud_errs.append(rec)
            elif true_q == "OUT_OF_SCOPE":
                oos_errs.append(rec)
            else:
                cross_errs.append(rec)
        elif pred_q == "HUMAN" and argmax_q != true_q:
            # Borderline high-confidence wrong argmax (deferred to HUMAN, still informative to audit)
            rc, fix = classify_root_cause(true_q, argmax_q, true_intent, row["text"], float(p_fraud[i]), float(H[i]))
            borderline_errs.append(dict(
                id=row["id"],
                text=row["text"],
                true_intent=true_intent,
                true_queue=true_q,
                pred_queue=f"HUMAN (top={argmax_q})",
                confidence=round(float(conf[i]), 4),
                p_fraud=round(float(p_fraud[i]), 4),
                entropy=round(float(H[i]), 4),
                error_type="BORDERLINE_DEFERRED_WRONG_TOP1",
                root_cause_tag=rc,
                proposed_fix=fix,
            ))

    oos_errs.sort(key=lambda r: -r["confidence"])
    cross_errs.sort(key=lambda r: -r["confidence"])
    borderline_errs.sort(key=lambda r: -r["confidence"])

    selected = (fraud_errs + oos_errs + cross_errs + borderline_errs)[:30]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(selected).to_csv(out_csv, index=False)

    # Cross-queue confusion counts across all validation in-domain argmax errors (for CHANGE_REQUESTS.md)
    pair_counts = Counter()
    intent_confusions = Counter()
    for i, row in val_in_df.reset_index(drop=True).iterrows():
        pred_q = QUEUES[int(Q[i].argmax())]
        true_q = row["queue"]
        if pred_q != true_q:
            pair_counts[f"{true_q} -> {pred_q}"] += 1
            intent_confusions[f"{row['category']} ({true_q}) -> {pred_q}"] += 1

    summary = {
        "total_auto_misroutes_stage3": len(fraud_errs) + len(oos_errs) + len(cross_errs),
        "fraud_misses_stage3": len(fraud_errs),
        "oos_false_accepts_stage3": len(oos_errs),
        "cross_queue_misroutes_stage3": len(cross_errs),
        "rows_written": len(selected),
        "top_queue_confusions": pair_counts.most_common(10),
        "top_intent_confusions": intent_confusions.most_common(12),
    }
    confusion_json.parent.mkdir(parents=True, exist_ok=True)
    confusion_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
