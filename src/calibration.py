"""Post-hoc temperature scaling, 77-intent Shannon entropy OOS gate, Bayes-risk PolicyRouter,
and one-command trade-off chart generator (D5).
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np

from src.common import ROOT, QUEUES, FRAUD_IDX, queue_probs, score, meets


def softmax_temp(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(T), 1e-4)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll_loss(logits: np.ndarray, y_true: np.ndarray, T: float) -> float:
    P = softmax_temp(logits, T)
    p_true = np.clip(P[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on validation logits by minimizing NLL."""
    # Coarse grid search followed by golden-section refinement (zero extra deps)
    grid = np.linspace(0.25, 4.0, 76)
    losses = [nll_loss(logits, y_true, float(t)) for t in grid]
    best_i = int(np.argmin(losses))
    lo = float(grid[max(0, best_i - 1)])
    hi = float(grid[min(len(grid) - 1, best_i + 1)])
    phi = (math.sqrt(5) - 1) / 2
    for _ in range(30):
        m1 = hi - phi * (hi - lo)
        m2 = lo + phi * (hi - lo)
        if nll_loss(logits, y_true, m1) < nll_loss(logits, y_true, m2):
            hi = m2
        else:
            lo = m1
    return round((lo + hi) / 2.0, 4)


def normalized_entropy(P77: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalized 77-intent Shannon entropy H_norm in [0, 1] (Larson OOS signal)."""
    P = np.clip(P77, eps, 1.0)
    H = -np.sum(P * np.log(P), axis=1)
    return H / math.log(P.shape[1])


def route_cascade(P77: np.ndarray, intents: list, params: dict,
                  invalid_mask=None) -> tuple:
    """4-stage guardrailed Bayes-risk decision cascade.

    Returns (routes_idx, confidences, reason_codes, fraud_probs, entropies)
    where routes_idx uses -1 for HUMAN and 0..6 for QUEUES.
    """
    Q = queue_probs(P77, intents)
    H = normalized_entropy(P77)
    p_fraud = Q[:, FRAUD_IDX]
    q_best = Q.argmax(axis=1)
    p_best = Q.max(axis=1)

    tau_main = float(params["tau_main"])
    tau_fraud_route = float(params["tau_fraud_route"])
    tau_fraud_veto = float(params["tau_fraud_veto"])
    tau_H = float(params["tau_H"])

    n = len(P77)
    routes = np.full(n, -1, dtype=int)
    confs = p_best.copy()
    reasons = ["below_confidence_threshold"] * n

    for i in range(n):
        # Stage 1: Input / lexical guardrail
        if invalid_mask is not None and invalid_mask[i]:
            routes[i] = -1
            confs[i] = 0.0
            reasons[i] = "empty_or_oov_guardrail"
            continue

        # Stage 2: 77-intent Shannon entropy OOS/uncertainty gate
        if H[i] > tau_H:
            routes[i] = -1
            reasons[i] = "high_entropy_oos"
            continue

        # Stage 3: Asymmetric Fraud Gate (Bayes-risk safety boundary)
        if p_fraud[i] >= tau_fraud_route:
            routes[i] = FRAUD_IDX
            confs[i] = float(p_fraud[i])
            reasons[i] = "high_conf_fraud"
            continue
        if p_fraud[i] >= tau_fraud_veto:
            routes[i] = -1
            reasons[i] = "fraud_safety_veto"
            continue

        # Stage 4: Non-fraud queue gate with Bayes expected-cost check
        # E[Cost(q*)] = 40*(1 - p_q*) + 2000*p_FRAUD < 12 = E[Cost(HUMAN)]
        expected_cost = 40.0 * (1.0 - p_best[i]) + 2000.0 * p_fraud[i]
        if p_best[i] >= tau_main and expected_cost < 12.0:
            routes[i] = int(q_best[i])
            reasons[i] = "auto_routed"
        else:
            routes[i] = -1
            reasons[i] = "below_confidence_threshold"

    return routes, confs, reasons, p_fraud, H


def optimize_operating_point(logits_val_in: np.ndarray, y_val_intent: np.ndarray,
                             y_val_q: np.ndarray, logits_val_oos: np.ndarray,
                             intents: list) -> tuple:
    """Fit temperature T on validation in-domain logits, then sweep Bayes-risk cascade
    thresholds strictly on Validation to satisfy all 5 bank terms (with safety margin)
    and minimize cost per 1,000 messages.
    """
    T = fit_temperature(logits_val_in, y_val_intent)
    P_in = softmax_temp(logits_val_in, T)
    P_oos = softmax_temp(logits_val_oos, T)

    best = None
    for tau_H in [0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 1.0]:
        for tau_fraud_veto in [0.006, 0.01, 0.02, 0.03, 0.05]:
            for tau_fraud_route in [0.55, 0.65, 0.75, 0.85]:
                for tau_main in np.round(np.arange(0.65, 0.96, 0.02), 2):
                    params = {
                        "T": T,
                        "tau_main": float(tau_main),
                        "tau_fraud_route": float(tau_fraud_route),
                        "tau_fraud_veto": float(tau_fraud_veto),
                        "tau_H": float(tau_H),
                    }
                    r_in, *_ = route_cascade(P_in, intents, params)
                    r_oos, *_ = route_cascade(P_oos, intents, params)
                    s = score(r_in, y_val_q, r_oos)
                    ok = meets(s)
                    # Prefer strict safety margin on validation (0 fraud missed, <=8% OOS, >=75% auto)
                    safe_margin = (
                        ok
                        and s["fraud_misrouted"] == 0
                        and s["oos_auto"] <= int(0.08 * s["oos_total"])
                        and s["auto_share"] >= 0.75
                    )
                    key = (not ok, not safe_margin, s["cost_per_1000"])
                    if best is None or key < best[0]:
                        best = (key, params, s, ok)

    return best[1], best[2], best[3]


def plot_tradeoff_chart(val_probs_path: Path = ROOT / "results" / "val" / "val_probs.npz",
                        op_path: Path = ROOT / "configs" / "operating_point.json",
                        out_path: Path = ROOT / "results" / "val" / "tradeoff_chart.png"):
    """One-command regeneration of results/val/tradeoff_chart.png (D5)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = np.load(val_probs_path, allow_pickle=True)
    op = json.loads(op_path.read_text(encoding="utf-8"))
    intents = list(data["intents"])
    y_val_q = data["y_val_q"]

    thresholds = np.round(np.arange(0.30, 0.98, 0.02), 2)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
    fig.suptitle(
        "Validation Threshold Trade-Off Curves & Calibrated Bayes-Risk Operating Points",
        fontsize=13, fontweight="bold"
    )

    series_cfg = [
        ("baseline", "TF-IDF + LR", "#1f77b4", data["baseline_logits_in"], data["baseline_logits_oos"]),
        ("neural", "PyTorch EmbeddingBag (3-seed)", "#d62728", data["neural_logits_in"], data["neural_logits_oos"]),
    ]

    for key, label, color, l_in, l_oos in series_cfg:
        T = op[key]["T"]
        P_in = softmax_temp(l_in, T)
        P_oos = softmax_temp(l_oos, T)
        Q_in = queue_probs(P_in, intents)
        Q_oos = queue_probs(P_oos, intents)

        auto_pct, mis_pct, oos_pct, fraud_cnt, costs = [], [], [], [], []
        for thr in thresholds:
            r_in = np.where(Q_in.max(1) >= thr, Q_in.argmax(1), -1)
            r_oos = np.where(Q_oos.max(1) >= thr, Q_oos.argmax(1), -1)
            s = score(r_in, y_val_q, r_oos)
            auto_pct.append(s["auto_share"] * 100.0)
            mis_pct.append(s["misroute_rate_of_auto"] * 100.0)
            oos_pct.append(s["oos_auto"] / max(s["oos_total"], 1) * 100.0)
            fraud_cnt.append(s["fraud_misrouted"])
            costs.append(s["cost_per_1000"])

        # Calibrated cascade operating point
        r_in_op, *_ = route_cascade(P_in, intents, op[key])
        r_oos_op, *_ = route_cascade(P_oos, intents, op[key])
        s_op = score(r_in_op, y_val_q, r_oos_op)

        # Panel 1: Automation Coverage vs Cost per 1,000
        axes[0, 0].plot(auto_pct, costs, label=f"{label} (flat sweep)", color=color, linewidth=2)
        axes[0, 0].scatter(
            [s_op["auto_share"] * 100.0], [s_op["cost_per_1000"]],
            color=color, edgecolor="black", s=110, zorder=5,
            label=f"{label} OP (Rs {s_op['cost_per_1000']:,.0f}, {s_op['auto_share']*100:.1f}%)"
        )

        # Panel 2: Threshold vs Misroute Rate (%)
        axes[0, 1].plot(thresholds, mis_pct, label=label, color=color, linewidth=2)
        axes[0, 1].scatter(
            [op[key]["tau_main"]], [s_op["misroute_rate_of_auto"] * 100.0],
            color=color, edgecolor="black", s=100, zorder=5
        )

        # Panel 3: Threshold vs OOS Auto-Routed (%)
        axes[1, 0].plot(thresholds, oos_pct, label=label, color=color, linewidth=2)
        axes[1, 0].scatter(
            [op[key]["tau_main"]], [s_op["oos_auto"] / max(s_op["oos_total"], 1) * 100.0],
            color=color, edgecolor="black", s=100, zorder=5
        )

        # Panel 4: Threshold vs Fraud Missed Count
        axes[1, 1].plot(thresholds, fraud_cnt, label=label, color=color, linewidth=2)
        axes[1, 1].scatter(
            [op[key]["tau_main"]], [s_op["fraud_misrouted"]],
            color=color, edgecolor="black", s=100, zorder=5
        )

    # Bank hard limits
    axes[0, 0].axvline(70.0, color="gray", linestyle="--", label="Min 70% auto limit")
    axes[0, 0].axhline(12000.0, color="black", linestyle=":", label="All-human Rs 12,000 limit")
    axes[0, 0].set_xlabel("Messages Auto-Routed (%)")
    axes[0, 0].set_ylabel("Cost per 1,000 Messages (Rs)")
    axes[0, 0].set_title("Automation Coverage vs. Bank Cost")
    axes[0, 0].set_ylim(0, min(25000, axes[0, 0].get_ylim()[1]))
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].axhline(3.0, color="black", linestyle="--", label="Max 3.0% misroute limit")
    axes[0, 1].set_xlabel("Confidence Threshold")
    axes[0, 1].set_ylabel("Misroutes Among Auto-Routed (%)")
    axes[0, 1].set_title("Threshold vs. Misroute Rate")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].axhline(10.0, color="black", linestyle="--", label="Max 10% OOS auto-routed limit")
    axes[1, 0].set_xlabel("Confidence Threshold")
    axes[1, 0].set_ylabel("Out-of-Scope Auto-Routed (%)")
    axes[1, 0].set_title("Threshold vs. OOS Leakage (Larson et al.)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].axhline(1.0, color="black", linestyle="--", label="Proportional val fraud limit (<=1.98)")
    axes[1, 1].set_xlabel("Confidence Threshold")
    axes[1, 1].set_ylabel("Fraud Messages Misrouted (Val Count)")
    axes[1, 1].set_title("Threshold vs. Fraud Misses (Rs 2,000 Penalty)")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved trade-off chart to {out_path}")


def main():
    p = argparse.ArgumentParser(description="Calibration & trade-off chart CLI")
    p.add_argument("--plot-tradeoff", action="store_true", help="Regenerate results/val/tradeoff_chart.png")
    args = p.parse_args()
    if args.plot_tradeoff:
        plot_tradeoff_chart()
    else:
        p.print_help()


if __name__ == "__main__":
    main()
