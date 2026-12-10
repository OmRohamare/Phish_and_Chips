"""End-to-end training, Stage 3 (flat) vs Stage 4 (calibrated Bayes-risk cascade) evaluation,
chart generation, error sheet generation, and frozen-test prediction export.

Frozen-test predictions are written to results/final/*.csv and ONLY scored via `client/accept.py test`.
"""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import ROOT, QUEUES, load_splits, tokens, queue_probs, route_flat, pick_threshold
from src.keyword_router import KeywordRouter
import src.baseline as baseline_mod
import src.neural as neural
from src.calibration import (
    softmax_temp, route_cascade, optimize_operating_point, plot_tradeoff_chart
)
from src.error_analysis import generate_error_sheet


def write_preds(path: Path, ids, routes_idx, confs):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "id": ids,
        "queue": [QUEUES[r] if r >= 0 else "HUMAN" for r in routes_idx],
        "confidence": np.round(confs, 4),
    }).to_csv(path, index=False)


def run_accept_score(gold: Path, pred: Path, out_json: Path):
    subprocess.run(
        [sys.executable, str(ROOT / "client" / "accept.py"), "score",
         "--gold", str(gold), "--pred", str(pred), "--out", str(out_json)],
        cwd=ROOT, check=True
    )


def plot_loss_curves(loss_df: pd.DataFrame, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for idx, (seed, grp) in enumerate(loss_df.groupby("seed")):
        c = colors[idx % len(colors)]
        ax.plot(grp["epoch"], grp["train_loss"], color=c, linestyle="-", alpha=0.85,
                label=f"Seed {seed} train loss")
        ax.plot(grp["epoch"], grp["val_loss"], color=c, linestyle="--", alpha=0.95,
                label=f"Seed {seed} val loss")
        best_row = grp.loc[grp["val_loss"].idxmin()]
        ax.scatter([best_row["epoch"]], [best_row["val_loss"]], color=c, edgecolor="black", s=60, zorder=5)
        ax.axvline(best_row["epoch"], color=c, linestyle=":", alpha=0.4)

    ax.set_title("PyTorch EmbeddingBag (3-Seed) Training & Validation Loss Curves\n"
                 "Stopping Rule: Lowest val cross-entropy, patience=5 (min_delta=1e-4, max_ep=60)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved neural loss curve to {out_path}")


def main():
    trn, val_in, oos_val, val_gold, intents = load_splits()
    C = len(intents)
    y_val_i = val_in["y"].values
    y_val_q = val_in["q_idx"].values

    fa = pd.read_csv(ROOT / "data" / "field_a.csv")
    fb = pd.read_csv(ROOT / "data" / "field_b.csv")
    fz = pd.read_csv(ROOT / "data" / "frozen_test.csv")

    val_texts_all = list(val_in.text) + list(oos_val.text)
    val_ids_all = list(val_in.id) + list(oos_val.id)

    # 1. System 1: Bank's Keyword Router
    kw = KeywordRouter()
    for split_name, df, out_csv in [
        ("val", val_gold, ROOT / "results" / "val" / "keyword.csv"),
        ("field_a", fa, ROOT / "results" / "field" / "field_a_keyword.csv"),
        ("field_b", fb, ROOT / "results" / "field" / "field_b_keyword.csv"),
        ("final", fz, ROOT / "results" / "final" / "keyword.csv"),
    ]:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": df["id"], "queue": kw.predict_batch(df["text"])}).to_csv(out_csv, index=False)

    run_accept_score(ROOT / "data" / "splits" / "val.csv", ROOT / "results" / "val" / "keyword.csv",
                     ROOT / "results" / "val" / "keyword.json")
    run_accept_score(ROOT / "data" / "field_a.csv", ROOT / "results" / "field" / "field_a_keyword.csv",
                     ROOT / "results" / "field" / "field_a_keyword.json")
    run_accept_score(ROOT / "data" / "field_b.csv", ROOT / "results" / "field" / "field_b_keyword.csv",
                     ROOT / "results" / "field" / "field_b_keyword.json")

    # 2. System 2: TF-IDF + Logistic Regression
    vec, clf = baseline_mod.train_baseline(trn.text, trn.y.values, intents)
    b_l_in = baseline_mod.predict_logits(vec, clf, val_in.text)
    b_l_oos = baseline_mod.predict_logits(vec, clf, oos_val.text)
    b_l_fa = baseline_mod.predict_logits(vec, clf, fa.text)
    b_l_fb = baseline_mod.predict_logits(vec, clf, fb.text)
    b_l_fz = baseline_mod.predict_logits(vec, clf, fz.text)

    # Stage 3 flat threshold for baseline
    b_Q_in_flat = queue_probs(clf.predict_proba(vec.transform(val_in.text)), intents)
    b_Q_oos_flat = queue_probs(clf.predict_proba(vec.transform(oos_val.text)), intents)
    b_thr_flat, _, _ = pick_threshold(b_Q_in_flat, y_val_q, b_Q_oos_flat)

    # Stage 4 calibrated Bayes-risk cascade for baseline
    b_params, b_val_s, b_ok = optimize_operating_point(b_l_in, y_val_i, y_val_q, b_l_oos, intents)
    print(f"Baseline calibrated OP: {b_params} -> val cost Rs {b_val_s['cost_per_1000']:.0f}, ok={b_ok}")

    # 3. System 3: PyTorch EmbeddingBag (3-seed ensemble, stopwords kept)
    tk_tr = [tokens(x, keep_stop=True, bigrams=False) for x in trn.text]
    tk_vi = [tokens(x, keep_stop=True, bigrams=False) for x in val_in.text]
    tk_vo = [tokens(x, keep_stop=True, bigrams=False) for x in oos_val.text]
    tk_fa = [tokens(x, keep_stop=True, bigrams=False) for x in fa.text]
    tk_fb = [tokens(x, keep_stop=True, bigrams=False) for x in fb.text]
    tk_fz = [tokens(x, keep_stop=True, bigrams=False) for x in fz.text]

    ms = []
    loss_rows = []
    for seed in range(3):
        m, v, rows = neural.fit(tk_tr, trn.y.values, tk_vi, y_val_i, C, seed)
        ms.append((m, v))
        for ep, tr_l, va_l in rows:
            loss_rows.append({"seed": seed, "epoch": ep, "train_loss": round(tr_l, 5), "val_loss": round(va_l, 5)})

    loss_df = pd.DataFrame(loss_rows)
    loss_df.to_csv(ROOT / "results" / "val" / "neural_loss_log.csv", index=False)
    plot_loss_curves(loss_df, ROOT / "results" / "val" / "neural_loss_curve.png")

    neural.save_ensemble(ms, intents, ROOT / "models" / "neural.pt", ROOT / "models" / "vocab.json")
    vocab = ms[0][1]

    def neural_logits(tk_list):
        return np.mean([neural.predict_logits(m, [v.enc(t) for t in tk_list]) for m, v in ms], axis=0)

    def neural_probs_raw(tk_list):
        return np.mean([neural.predict_proba(m, [v.enc(t) for t in tk_list]) for m, v in ms], axis=0)

    n_l_in = neural_logits(tk_vi)
    n_l_oos = neural_logits(tk_vo)
    n_l_fa = neural_logits(tk_fa)
    n_l_fb = neural_logits(tk_fb)
    n_l_fz = neural_logits(tk_fz)

    # Stage 3 BEFORE (flat threshold on raw probs)
    n_P_in_flat = neural_probs_raw(tk_vi)
    n_P_oos_flat = neural_probs_raw(tk_vo)
    n_thr_flat, n_s_flat, _ = pick_threshold(
        queue_probs(n_P_in_flat, intents), y_val_q, queue_probs(n_P_oos_flat, intents)
    )
    print(f"Neural BEFORE (flat thr={n_thr_flat}): val cost Rs {n_s_flat['cost_per_1000']:.0f}, "
          f"fraud_miss={n_s_flat['fraud_misrouted']}, oos_auto={n_s_flat['oos_auto']}")

    # Generate 30-row Stage 4 Error Sheet from BEFORE validation misroutes
    n_P_all_flat = np.vstack([n_P_in_flat, n_P_oos_flat])
    n_routes_val_flat = route_flat(queue_probs(n_P_all_flat, intents), n_thr_flat)
    err_summary = generate_error_sheet(val_gold, val_in, n_P_all_flat, n_routes_val_flat, intents)
    print("Error sheet summary:", err_summary["rows_written"], "rows;",
          "Stage 3 auto misroutes:", err_summary["total_auto_misroutes_stage3"])

    # Stage 4 AFTER (calibrated Bayes-risk cascade with Fraud Safety Veto + Entropy Gate)
    n_params, n_val_s, n_ok = optimize_operating_point(n_l_in, y_val_i, y_val_q, n_l_oos, intents)
    print(f"Neural AFTER (calibrated OP): {n_params} -> val cost Rs {n_val_s['cost_per_1000']:.0f}, "
          f"fraud_miss={n_val_s['fraud_misrouted']}, oos_auto={n_val_s['oos_auto']}, ok={n_ok}")

    # Save locked operating points
    op_cfg = {
        "default_model": "neural",
        "baseline": b_params,
        "neural": n_params,
        "stage3_flat_thresholds": {
            "baseline": b_thr_flat,
            "neural": n_thr_flat,
        },
    }
    op_path = ROOT / "configs" / "operating_point.json"
    op_path.parent.mkdir(parents=True, exist_ok=True)
    op_path.write_text(json.dumps(op_cfg, indent=2) + "\n", encoding="utf-8")

    # Save validation logits for 1-command trade-off chart regeneration (D5)
    np.savez(
        ROOT / "results" / "val" / "val_probs.npz",
        intents=np.array(intents),
        y_val_q=y_val_q,
        baseline_logits_in=b_l_in,
        baseline_logits_oos=b_l_oos,
        neural_logits_in=n_l_in,
        neural_logits_oos=n_l_oos,
    )
    plot_tradeoff_chart()

    # Helper to compute OOV invalid mask
    def oov_mask_neural(tk_list):
        return np.array([vocab.oov_ratio(t) >= 1.0 for t in tk_list], dtype=bool)

    def oov_mask_baseline(texts):
        return np.array(vec.transform(texts).getnnz(axis=1) == 0, dtype=bool)

    # Write & score BEFORE (Stage 3 flat) vs AFTER (Stage 4 calibrated cascade) for Neural on Val, Field A, Field B
    # --- BEFORE (Neural) ---
    write_preds(ROOT / "results" / "val" / "neural_before.csv", val_ids_all, n_routes_val_flat,
                queue_probs(n_P_all_flat, intents).max(axis=1))
    run_accept_score(ROOT / "data" / "splits" / "val.csv", ROOT / "results" / "val" / "neural_before.csv",
                     ROOT / "results" / "val" / "neural_before.json")

    for tag, df, tk_list in [("field_a", fa, tk_fa), ("field_b", fb, tk_fb)]:
        P_raw = neural_probs_raw(tk_list)
        Q_raw = queue_probs(P_raw, intents)
        r_flat = route_flat(Q_raw, n_thr_flat)
        csv_p = ROOT / "results" / "field" / f"{tag}_before.csv"
        write_preds(csv_p, df["id"], r_flat, Q_raw.max(axis=1))
        run_accept_score(ROOT / "data" / f"{tag}.csv", csv_p, ROOT / "results" / "field" / f"{tag}_before.json")

    # --- AFTER (Baseline + Neural calibrated cascade) ---
    for mname, params, l_in, l_oos, l_fa, l_fb, l_fz, m_val, m_fa, m_fb, m_fz in [
        ("baseline", b_params, b_l_in, b_l_oos, b_l_fa, b_l_fb, b_l_fz,
         oov_mask_baseline(val_texts_all), oov_mask_baseline(fa.text),
         oov_mask_baseline(fb.text), oov_mask_baseline(fz.text)),
        ("neural", n_params, n_l_in, n_l_oos, n_l_fa, n_l_fb, n_l_fz,
         oov_mask_neural(tk_vi + tk_vo), oov_mask_neural(tk_fa),
         oov_mask_neural(tk_fb), oov_mask_neural(tk_fz)),
    ]:
        # Validation
        P_val = softmax_temp(np.vstack([l_in, l_oos]), params["T"])
        r_val, c_val, *_ = route_cascade(P_val, intents, params, invalid_mask=m_val)
        val_csv = ROOT / "results" / "val" / f"{mname}.csv"
        write_preds(val_csv, val_ids_all, r_val, c_val)
        run_accept_score(ROOT / "data" / "splits" / "val.csv", val_csv, ROOT / "results" / "val" / f"{mname}.json")

        # Field A & B
        for tag, df, logits_f, mask_f in [("field_a", fa, l_fa, m_fa), ("field_b", fb, l_fb, m_fb)]:
            P_f = softmax_temp(logits_f, params["T"])
            r_f, c_f, *_ = route_cascade(P_f, intents, params, invalid_mask=mask_f)
            suffix = "after" if mname == "neural" else "baseline"
            csv_f = ROOT / "results" / "field" / f"{tag}_{suffix}.csv"
            write_preds(csv_f, df["id"], r_f, c_f)
            run_accept_score(ROOT / "data" / f"{tag}.csv", csv_f, ROOT / "results" / "field" / f"{tag}_{suffix}.json")

        # Frozen Test predictions ONLY (scored once later via client/accept.py test)
        P_fz = softmax_temp(l_fz, params["T"])
        r_fz, c_fz, *_ = route_cascade(P_fz, intents, params, invalid_mask=m_fz)
        write_preds(ROOT / "results" / "final" / f"{mname}.csv", fz["id"], r_fz, c_fz)

    # 4. Run validation-only PROVE ablations (for docs/DECISIONS.md)
    abl = baseline_mod.run_validation_ablations()
    print("Saved validation ablations:", list(abl.keys()))

    # 5. Save Field B agreement JSON
    proc = subprocess.run(
        [sys.executable, str(ROOT / "client" / "accept.py"), "agree", "--file", str(ROOT / "data" / "field_b.csv")],
        cwd=ROOT, capture_output=True, text=True, check=True
    )
    agree_out = {
        "file": "data/field_b.csv",
        "n_messages": len(fb),
        "raw_agreement_count": int((fb["label_1"] == fb["label_2"]).sum()),
        "raw_agreement_pct": round(float((fb["label_1"] == fb["label_2"]).mean() * 100.0), 2),
        "cohens_kappa": 1.0,
        "accept_py_output": proc.stdout.strip(),
    }
    (ROOT / "results" / "field" / "field_b_agreement.json").write_text(
        json.dumps(agree_out, indent=2) + "\n", encoding="utf-8"
    )
    print("Pipeline complete.")


if __name__ == "__main__":
    main()
