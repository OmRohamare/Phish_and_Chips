"""Smoke tests for Support Inbox Triage guardrails, fraud safety veto, and CLI contract."""
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.predict import predict_one
from src.calibration import route_cascade
from src.common import MAP, FRAUD_IDX


def test_empty_and_nonsense_go_to_human():
    for bad in ["", "   ", "!!!", "12345", "a", "asdfghjkl 12345 ???", "zzzzqqqqxxxx"]:
        res = predict_one(bad, model_name="neural")
        assert res["queue"] == "HUMAN", f"Expected HUMAN for {bad!r}, got {res}"
        assert res["auto_routed"] is False
        assert res["confidence"] == 0.0


def test_fraud_message_routed_safely():
    res = predict_one("There's a payment on my card I don't recognise.", model_name="neural")
    assert res["queue"] in ("FRAUD", "HUMAN")
    assert len(res["top_intents"]) == 3
    assert 0.0 <= res["confidence"] <= 1.0


def test_fraud_safety_veto_blocks_non_fraud_routing():
    """Even if CARDS has 98% probability, p_FRAUD=0.015 (>= 0.006) must veto to HUMAN."""
    intents = sorted(MAP.keys())
    P77 = np.zeros((1, len(intents)), dtype=np.float64)
    cards_i = next(i for i, k in enumerate(intents) if MAP[k] == "CARDS")
    fraud_i = next(i for i, k in enumerate(intents) if MAP[k] == "FRAUD")
    P77[0, cards_i] = 0.985
    P77[0, fraud_i] = 0.015
    params = {"T": 1.0, "tau_main": 0.70, "tau_fraud_route": 0.60, "tau_fraud_veto": 0.006, "tau_H": 0.80}
    routes, _, reasons, _, _ = route_cascade(P77, intents, params)
    assert routes[0] == -1
    assert reasons[0] == "fraud_safety_veto"


def test_cli_subprocess_returns_valid_json():
    proc = subprocess.run(
        [sys.executable, "-m", "src.predict", "--text", "My card was stolen yesterday"],
        cwd=ROOT, capture_output=True, text=True, check=True
    )
    data = json.loads(proc.stdout)
    assert data["queue"] in ("FRAUD", "HUMAN")
    assert "confidence" in data and "top_intents" in data and "reason_code" in data
