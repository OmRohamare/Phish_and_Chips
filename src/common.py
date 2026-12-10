"""Shared utilities: official queue map, leak-free split loading, tokenizers, and scoring."""
import csv
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
SEED = 42
QUEUES = ["FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH"]
FRAUD_IDX = QUEUES.index("FRAUD")

with open(ROOT / "client" / "intent_to_queue.csv", encoding="utf-8") as _f:
    MAP = {r["intent"]: r["queue"] for r in csv.DictReader(_f)}


def queue_of(intent: str) -> str:
    return MAP[intent]


def norm(t: str) -> str:
    """Same normalization as client/accept.py leaks."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(t).lower())).strip()


def load_splits():
    """Load committed leak-free splits (train.csv, val.csv) plus intents list.
    Returns (trn_df, val_in_df, oos_val_df, val_gold_df, intents).
    """
    trn = pd.read_csv(ROOT / "data" / "splits" / "train.csv")
    val_gold = pd.read_csv(ROOT / "data" / "splits" / "val.csv")
    intents = sorted(MAP.keys())
    i2id = {c: i for i, c in enumerate(intents)}
    trn["y"] = trn["category"].map(i2id)

    # Split val_gold into in-domain and OOS; recover intent for in-domain val rows from banking77_train
    val_in = val_gold[val_gold["queue"] != "OUT_OF_SCOPE"].copy().reset_index(drop=True)
    oos_val = val_gold[val_gold["queue"] == "OUT_OF_SCOPE"].copy().reset_index(drop=True)

    # Map in-domain val texts back to their 77-intent labels if raw train exists
    raw_tr = RAW / "banking77_train.csv"
    if raw_tr.exists():
        b77 = pd.read_csv(raw_tr)
        b77["norm"] = b77["text"].map(norm)
        t2cat = dict(zip(b77["norm"], b77["category"]))
        val_in["category"] = val_in["text"].map(norm).map(t2cat)
        val_in["y"] = val_in["category"].map(i2id)
    val_in["q_idx"] = val_in["queue"].map(QUEUES.index)
    return trn, val_in, oos_val, val_gold, intents


def load_data():
    """Re-create train/val from Banking77 train only; frozen test is read-only."""
    tr = pd.read_csv(RAW / "banking77_train.csv")
    intents = sorted(tr.category.unique())
    i2id = {c: i for i, c in enumerate(intents)}
    tr["y"] = tr.category.map(i2id)
    tr["norm"] = tr.text.map(norm)
    fz = pd.read_csv(ROOT / "data" / "frozen_test.csv")
    fa = pd.read_csv(ROOT / "data" / "field_a.csv")
    banned = set(fz.text.map(norm)) | set(fa.text.map(norm))
    tr = tr.drop_duplicates("norm")
    tr = tr[~tr.norm.isin(banned)].reset_index(drop=True)
    trn, val = train_test_split(tr, test_size=0.15, random_state=SEED, stratify=tr.y)
    trn, val = trn.reset_index(drop=True), val.reset_index(drop=True)
    te = fz[fz.source == "banking77_test"].copy().reset_index(drop=True)
    te["y"] = te.intent.map(i2id)
    oos_val = list(pd.read_csv(ROOT / "data" / "oos_val.csv").text)
    oos_test = list(fz[fz.source != "banking77_test"].text)
    return trn, val, te, oos_val, oos_test, intents


# ---------- Tokenizers ----------
TOK = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
STOP = set(ENGLISH_STOP_WORDS)
NEG = {"not", "no", "never", "cannot", "nothing", "nobody", "none", "without"}


def tokens(text: str, keep_stop: bool = True, bigrams: bool = False):
    t = TOK.findall(str(text).lower())
    out = []
    for w in t:
        if w.endswith("n't") or w in ("cant", "dont", "wont", "didnt", "isnt", "doesnt"):
            out += [w, "not"]
        else:
            out.append(w)
    if not keep_stop:
        out = [w for w in out if w not in STOP]
    if bigrams:
        out = out + [a + "_" + b for a, b in zip(out, out[1:])]
    return out


# ---------- Queue Marginalization & Scoring ----------
def queue_probs(P: np.ndarray, intents: list) -> np.ndarray:
    """Marginalize 77-intent probabilities into the 7 bank queues."""
    q = np.array([QUEUES.index(queue_of(i)) for i in intents])
    Q = np.zeros((P.shape[0], len(QUEUES)), dtype=np.float64)
    for k in range(len(QUEUES)):
        Q[:, k] = P[:, q == k].sum(axis=1)
    return Q


def route_flat(Q: np.ndarray, thr: float) -> np.ndarray:
    """Stage 3 baseline: single symmetric confidence threshold."""
    pred = Q.argmax(axis=1)
    conf = Q.max(axis=1)
    return np.where(conf >= thr, pred, -1)


def score(route_in: np.ndarray, true_q: np.ndarray, route_oos: np.ndarray,
          m_unit: int = 40, h_unit: int = 12, f_unit: int = 2000) -> dict:
    """Compute bank cost & 5 acceptance metrics on in-domain + OOS arrays."""
    n = len(route_in) + len(route_oos)
    auto_in = route_in >= 0
    mis_in = auto_in & (route_in != true_q)
    fraud = true_q == FRAUD_IDX
    fraud_mis = int((fraud & auto_in & (route_in != FRAUD_IDX)).sum())
    oos_auto = int((route_oos >= 0).sum())
    m = int(mis_in.sum()) + oos_auto
    h = int((~auto_in).sum()) + int((route_oos < 0).sum())
    auto = int(auto_in.sum()) + oos_auto
    return dict(
        n=n,
        fraud_misrouted=fraud_mis,
        fraud_total=int(fraud.sum()),
        oos_auto=oos_auto,
        oos_total=len(route_oos),
        misroutes=m,
        human=h,
        auto=auto,
        auto_share=auto / max(n, 1),
        misroute_rate_of_auto=m / max(auto, 1),
        cost_per_1000=(m_unit * m + h_unit * h + f_unit * fraud_mis) / max(n, 1) * 1000.0,
    )


def meets(s: dict) -> bool:
    """Check whether score dict satisfies all 5 bank acceptance terms."""
    fraud_ok = (s["fraud_total"] == 0) or (s["fraud_misrouted"] <= 4 * s["fraud_total"] / 240.0 + 1e-12)
    oos_ok = (s["oos_total"] == 0) or (s["oos_auto"] <= 30 * s["oos_total"] / 300.0 + 1e-12)
    return bool(
        fraud_ok
        and oos_ok
        and s["misroute_rate_of_auto"] <= 0.03 + 1e-12
        and s["auto_share"] >= 0.70 - 1e-12
        and s["cost_per_1000"] < 12000.0
    )


def pick_threshold(Q_in: np.ndarray, y_q: np.ndarray, Q_oos: np.ndarray):
    """Single-threshold sweep (Stage 3 baseline)."""
    best = None
    for thr in np.round(np.arange(0.20, 0.99, 0.01), 2):
        s = score(route_flat(Q_in, thr), y_q, route_flat(Q_oos, thr))
        ok = meets(s)
        key = (not ok, s["cost_per_1000"])
        if best is None or key < best[0]:
            best = (key, float(thr), s, ok)
    return best[1], best[2], best[3]
