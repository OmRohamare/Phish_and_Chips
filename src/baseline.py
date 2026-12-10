"""System 2: Classical TF-IDF + Multinomial Logistic Regression baseline and validation ablations."""
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from src.common import ROOT, QUEUES, queue_of, queue_probs, score, meets, pick_threshold, load_splits
from src.calibration import optimize_operating_point, softmax_temp, route_cascade


def train_baseline(trn_texts, trn_y, intents, save_path: Path = ROOT / "models" / "baseline.joblib"):
    """Train TF-IDF (1,2) + LogisticRegression(C=20) on train split only and save with joblib."""
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X_tr = vec.fit_transform(trn_texts)
    clf = LogisticRegression(max_iter=2000, C=20, random_state=42)
    clf.fit(X_tr, trn_y)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vec": vec, "clf": clf, "intents": intents}, save_path)
    return vec, clf


def predict_logits(vec, clf, texts) -> np.ndarray:
    """Return decision-function logits (shape N x C) for temperature scaling."""
    X = vec.transform(texts)
    return clf.decision_function(X)


def run_validation_ablations(out_path: Path = ROOT / "results" / "val" / "ablations.json") -> dict:
    """Run mandatory PROVE ablations strictly on Validation (eliminating >=3 alternatives with numbers)."""
    trn, val_in, oos_val, _, intents = load_splits()
    y_val_q = val_in["q_idx"].values
    y_val_i = val_in["y"].values
    results = {}

    # Alt 1: Train directly on 7 queues vs 77 intents marginalized to 7 queues
    vec7 = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    y_tr_q = trn["queue"].map(QUEUES.index).values
    clf7 = LogisticRegression(max_iter=2000, C=20, random_state=42).fit(vec7.fit_transform(trn.text), y_tr_q)
    Q_in_7 = clf7.predict_proba(vec7.transform(val_in.text))
    Q_oos_7 = clf7.predict_proba(vec7.transform(oos_val.text))
    thr7, s7, ok7 = pick_threshold(Q_in_7, y_val_q, Q_oos_7)
    results["alt_7_queues_direct"] = {"threshold": thr7, "all_terms_pass": ok7, **s7}

    # Alt 2: 77-intent TF-IDF + LR with class_weight="balanced"
    vec_b = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    clf_b = LogisticRegression(max_iter=2000, C=20, class_weight="balanced", random_state=42).fit(
        vec_b.fit_transform(trn.text), trn.y.values
    )
    Q_in_b = queue_probs(clf_b.predict_proba(vec_b.transform(val_in.text)), intents)
    Q_oos_b = queue_probs(clf_b.predict_proba(vec_b.transform(oos_val.text)), intents)
    thrb, sb, okb = pick_threshold(Q_in_b, y_val_q, Q_oos_b)
    results["alt_77_balanced_weights"] = {"threshold": thrb, "all_terms_pass": okb, **sb}

    # Alt 3: Word (1,2) + Char-wb (3,5) FeatureUnion TF-IDF + LR
    fu = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
    ])
    clf_c = LogisticRegression(max_iter=2000, C=10, random_state=42).fit(fu.fit_transform(trn.text), trn.y.values)
    Q_in_c = queue_probs(clf_c.predict_proba(fu.transform(val_in.text)), intents)
    Q_oos_c = queue_probs(clf_c.predict_proba(fu.transform(oos_val.text)), intents)
    thrc, sc, okc = pick_threshold(Q_in_c, y_val_q, Q_oos_c)
    results["alt_77_word_plus_char_tfidf"] = {"threshold": thrc, "all_terms_pass": okc, **sc}

    # Reference: 77-intent Word TF-IDF + LR (unweighted) — flat threshold vs calibrated Bayes-risk cascade
    vec_r = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    clf_r = LogisticRegression(max_iter=2000, C=20, random_state=42).fit(vec_r.fit_transform(trn.text), trn.y.values)
    Q_in_r = queue_probs(clf_r.predict_proba(vec_r.transform(val_in.text)), intents)
    Q_oos_r = queue_probs(clf_r.predict_proba(vec_r.transform(oos_val.text)), intents)
    thrr, sr, okr = pick_threshold(Q_in_r, y_val_q, Q_oos_r)
    results["baseline_77_flat_threshold"] = {"threshold": thrr, "all_terms_pass": okr, **sr}

    l_in = clf_r.decision_function(vec_r.transform(val_in.text))
    l_oos = clf_r.decision_function(vec_r.transform(oos_val.text))
    params_r, sr_cal, okr_cal = optimize_operating_point(l_in, y_val_i, y_val_q, l_oos, intents)
    results["baseline_77_calibrated_cascade"] = {"params": params_r, "all_terms_pass": okr_cal, **sr_cal}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results
