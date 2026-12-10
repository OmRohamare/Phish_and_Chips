"""Validation-only ablation: drop stopwords EXCEPT negations vs keep all vs drop all
(unigram, 3 seeds, early-stopped on validation). Never touches frozen_test.csv.
"""
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import load_splits, tokens, STOP, NEG
import src.neural as neural


def tk(x: str, mode: str):
    t = tokens(x, keep_stop=True, bigrams=False)
    if mode == "keep_all":
        return t
    if mode == "drop_all":
        return [w for w in t if w not in STOP]
    return [w for w in t if w not in STOP or w in NEG or w.endswith("n't")]


def main():
    trn, val_in, _, _, intents = load_splits()
    neg = np.array([any(w in NEG or w.endswith("n't") for w in tokens(x, True, False)) for x in val_in.text])
    lines = []
    for mode in ["keep_all", "drop_all_but_negations", "drop_all"]:
        a, an = [], []
        for seed in range(3):
            m, v, _ = neural.fit(
                [tk(x, mode) for x in trn.text], trn.y.values,
                [tk(x, mode) for x in val_in.text], val_in.y.values,
                len(intents), seed
            )
            P = neural.predict_proba(m, [v.enc(tk(x, mode)) for x in val_in.text]).argmax(1)
            a.append(accuracy_score(val_in.y.values, P))
            an.append(accuracy_score(val_in.y.values[neg], P[neg]))
        line = f"{mode:24s} val_acc {np.mean(a):.4f}+/-{np.std(a):.4f}  negation-msgs val_acc {np.mean(an):.4f}+/-{np.std(an):.4f}"
        print(line)
        lines.append(line)
    (ROOT / "results" / "ablation_negonly.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
