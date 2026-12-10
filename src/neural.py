"""System 3: Custom from-scratch PyTorch EmbeddingBag(mean) + Dropout + Linear(77) classifier."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn


class BagClassifier(nn.Module):
    def __init__(self, V: int, d: int, C: int, p: float = 0.3):
        super().__init__()
        self.emb = nn.EmbeddingBag(V, d, mode="mean", padding_idx=0)
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(d, C)

    def forward(self, ids, offsets):
        return self.out(self.drop(self.emb(ids, offsets)))


class Vocab:
    def __init__(self, docs=None, min_count: int = 2, itos=None):
        if itos is not None:
            self.itos = list(itos)
        else:
            c = Counter(t for d in docs for t in d)
            self.itos = ["<pad>", "<unk>"] + [t for t, n in c.items() if n >= min_count]
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def enc(self, d):
        return [self.stoi.get(t, 1) for t in d] or [1]

    def oov_ratio(self, d) -> float:
        if not d:
            return 1.0
        oov = sum(1 for t in d if t not in self.stoi)
        return oov / len(d)


def batchify(encs, idx):
    seqs = [encs[i] for i in idx]
    offs = torch.tensor([0] + [len(s) for s in seqs[:-1]], dtype=torch.long).cumsum(0)
    return torch.tensor([t for s in seqs for t in s], dtype=torch.long), offs


def predict_logits(model, encs) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(encs), 512):
            ids, offs = batchify(encs, range(s, min(s + 512, len(encs))))
            out.append(model(ids, offs).numpy())
    return np.vstack(out)


def predict_proba(model, encs) -> np.ndarray:
    logits = predict_logits(model, encs)
    logits = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def fit(tr_docs, ytr, va_docs, yva, C: int, seed: int, d: int = 128, lr: float = 3e-3,
        bs: int = 64, max_ep: int = 60, patience: int = 5, p: float = 0.3, log=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    vocab = Vocab(tr_docs)
    Xtr = [vocab.enc(x) for x in tr_docs]
    Xva = [vocab.enc(x) for x in va_docs]
    model = BagClassifier(len(vocab.itos), d, C, p=p)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
    lossf = nn.CrossEntropyLoss()
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    yva_t = torch.tensor(yva, dtype=torch.long)
    best, best_state, bad, rows = 1e9, None, 0, []
    for ep in range(1, max_ep + 1):
        model.train()
        perm = np.random.permutation(len(Xtr))
        tot = 0.0
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            ids, offs = batchify(Xtr, b)
            loss = lossf(model(ids, offs), ytr_t[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            ids, offs = batchify(Xva, range(len(Xva)))
            vl = lossf(model(ids, offs), yva_t).item()
        rows.append((ep, tot / len(perm), vl))
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    if log is not None:
        log.extend(rows)
    return model, vocab, rows


def save_ensemble(ms: list, intents: list, pt_path: Path, vocab_path: Path,
                  keep_stop: bool = True, bigrams: bool = False, d: int = 128, p: float = 0.3):
    """Save 3-seed PyTorch ensemble cleanly to models/neural.pt + models/vocab.json (no pickle)."""
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    # All seeds share the exact same training docs -> identical vocabulary
    vocab = ms[0][1]
    vocab_data = {
        "itos": vocab.itos,
        "intents": intents,
        "keep_stop": keep_stop,
        "bigrams": bigrams,
        "d": d,
        "p": p,
        "num_seeds": len(ms),
    }
    vocab_path.write_text(json.dumps(vocab_data, indent=2), encoding="utf-8")
    payload = {
        "state_dicts": [m.state_dict() for m, _ in ms],
        "V": len(vocab.itos),
        "d": d,
        "C": len(intents),
        "p": p,
    }
    torch.save(payload, pt_path)


def load_ensemble(pt_path: Path, vocab_path: Path):
    """Load saved PyTorch ensemble without retraining."""
    meta = json.loads(vocab_path.read_text(encoding="utf-8"))
    vocab = Vocab(itos=meta["itos"])
    payload = torch.load(pt_path, map_location="cpu", weights_only=True)
    models = []
    for sd in payload["state_dicts"]:
        m = BagClassifier(payload["V"], payload["d"], payload["C"], p=payload["p"])
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return models, vocab, meta
