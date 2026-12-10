"""Production zero-retraining CLI for Support Inbox Triage (R7, D1-D3).

Examples:
    python -m src.predict --text "There's a payment on my card I don't recognise."
    python -m src.predict --text ""
    python -m src.predict --input-csv data/field_b.csv --output-csv results/field/b_neural_after.csv --model neural
    python src/predict.py "my card isn't working"
"""
import argparse
import json
import re
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import QUEUES, queue_of, queue_probs, tokens
from src.calibration import softmax_temp, route_cascade
from src.keyword_router import KeywordRouter
import src.neural as neural

ALPHA_RE = re.compile(r"[a-zA-Z]")

_CACHE = {}


def _load_op():
    if "op" not in _CACHE:
        _CACHE["op"] = json.loads((ROOT / "configs" / "operating_point.json").read_text(encoding="utf-8"))
    return _CACHE["op"]


def _load_neural():
    if "neural" not in _CACHE:
        models, vocab, meta = neural.load_ensemble(ROOT / "models" / "neural.pt", ROOT / "models" / "vocab.json")
        _CACHE["neural"] = (models, vocab, meta)
    return _CACHE["neural"]


def _load_baseline():
    if "baseline" not in _CACHE:
        _CACHE["baseline"] = joblib.load(ROOT / "models" / "baseline.joblib")
    return _CACHE["baseline"]


def _load_keyword():
    if "keyword" not in _CACHE:
        _CACHE["keyword"] = KeywordRouter()
    return _CACHE["keyword"]


def is_invalid_input(text: str) -> bool:
    """Stage 1 lexical guardrail: empty, whitespace-only, or <2 alphabetic characters."""
    if not isinstance(text, str):
        return True
    s = text.strip()
    if not s or len(ALPHA_RE.findall(s)) < 2:
        return True
    return False


def predict_one(text: str, model_name: str = "neural") -> dict:
    """Predict structured triage JSON for a single customer message without retraining."""
    s = str(text or "")[:1000]  # cleanly truncate very long inputs
    if is_invalid_input(s):
        return {
            "queue": "HUMAN",
            "confidence": 0.0,
            "auto_routed": False,
            "reason_code": "empty_or_invalid_input",
            "fraud_probability": 0.0,
            "entropy_norm": 1.0,
            "top_intents": [],
            "model_version": f"{model_name}_v1-freeze",
        }

    if model_name == "keyword":
        q = _load_keyword().predict_one(s)
        return {
            "queue": q,
            "confidence": 1.0 if q != "HUMAN" else 0.0,
            "auto_routed": q != "HUMAN",
            "reason_code": "keyword_match" if q != "HUMAN" else "no_keyword_match",
            "fraud_probability": 1.0 if q == "FRAUD" else 0.0,
            "entropy_norm": 0.0 if q != "HUMAN" else 1.0,
            "top_intents": [],
            "model_version": "keyword_v1-freeze",
        }

    op = _load_op()[model_name]

    if model_name == "neural":
        models, vocab, meta = _load_neural()
        intents = meta["intents"]
        toks = tokens(s, keep_stop=meta["keep_stop"], bigrams=meta["bigrams"])
        if vocab.oov_ratio(toks) >= 1.0:
            return {
                "queue": "HUMAN",
                "confidence": 0.0,
                "auto_routed": False,
                "reason_code": "zero_vocab_overlap",
                "fraud_probability": 0.0,
                "entropy_norm": 1.0,
                "top_intents": [],
                "model_version": "neural_v1-freeze",
            }
        enc = [vocab.enc(toks)]
        logits = np.mean([neural.predict_logits(m, enc) for m in models], axis=0)
    elif model_name == "baseline":
        b = _load_baseline()
        vec, clf, intents = b["vec"], b["clf"], b["intents"]
        X = vec.transform([s])
        if X.nnz == 0:
            return {
                "queue": "HUMAN",
                "confidence": 0.0,
                "auto_routed": False,
                "reason_code": "zero_vocab_overlap",
                "fraud_probability": 0.0,
                "entropy_norm": 1.0,
                "top_intents": [],
                "model_version": "baseline_v1-freeze",
            }
        logits = clf.decision_function(X)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    P77 = softmax_temp(logits, op["T"])
    routes, confs, reasons, p_fraud, H = route_cascade(P77, intents, op)
    r = int(routes[0])
    queue = QUEUES[r] if r >= 0 else "HUMAN"

    top3_idx = np.argsort(P77[0])[::-1][:3]
    top_intents = [
        {"intent": intents[i], "prob": round(float(P77[0, i]), 4), "queue": queue_of(intents[i])}
        for i in top3_idx
    ]
    return {
        "queue": queue,
        "confidence": round(float(confs[0]), 4),
        "auto_routed": queue != "HUMAN",
        "reason_code": reasons[0],
        "fraud_probability": round(float(p_fraud[0]), 4),
        "entropy_norm": round(float(H[0]), 4),
        "top_intents": top_intents,
        "model_version": f"{model_name}_v1-freeze",
    }


def predict_csv(input_csv: Path, output_csv: Path, model_name: str = "neural"):
    df = pd.read_csv(input_csv)
    rows = []
    for _, row in df.iterrows():
        res = predict_one(row["text"], model_name=model_name)
        rows.append({"id": row["id"], "queue": res["queue"], "confidence": res["confidence"]})
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    print(f"Wrote {len(rows)} predictions to {output_csv}")


def main():
    p = argparse.ArgumentParser(description="Support Inbox Triage production CLI (zero retraining)")
    p.add_argument("--text", nargs="?", const="", default=None, help="Single customer message to route")
    p.add_argument("--input-csv", type=Path, default=None, help="Batch CSV with id,text columns")
    p.add_argument("--output-csv", type=Path, default=None, help="Output CSV path for batch predictions")
    p.add_argument("--model", choices=["neural", "baseline", "keyword"], default="neural")
    p.add_argument("positional", nargs="*", help="Optional positional text messages")
    args = p.parse_args()

    if args.input_csv:
        if not args.output_csv:
            sys.exit("STOP: --output-csv is required when using --input-csv.")
        predict_csv(args.input_csv, args.output_csv, model_name=args.model)
    elif args.text is not None:
        print(json.dumps(predict_one(args.text, model_name=args.model), indent=2))
    elif args.positional:
        for t in args.positional:
            print(json.dumps(predict_one(t, model_name=args.model), indent=2))
    else:
        for t in ["There's a payment on my card I don't recognise.", "", "asdfghjkl 12345 ???"]:
            print(json.dumps(predict_one(t, model_name=args.model), indent=2))


if __name__ == "__main__":
    main()
