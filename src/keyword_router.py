"""System 1: Bank's deterministic keyword router loaded from unmodified client/keyword_rules.csv."""
import csv
import re
from pathlib import Path
from src.common import ROOT


def load_rules(path: Path = ROOT / "client" / "keyword_rules.csv"):
    with open(path, encoding="utf-8") as f:
        return [(r["queue"], re.compile(r["pattern"], re.I)) for r in csv.DictReader(f)]


class KeywordRouter:
    def __init__(self, path: Path = ROOT / "client" / "keyword_rules.csv"):
        self.rules = load_rules(path)

    def predict_one(self, text: str) -> str:
        t = str(text or "")
        for q, pat in self.rules:
            if pat.search(t):
                return q
        return "HUMAN"

    def predict_batch(self, texts) -> list:
        return [self.predict_one(t) for t in texts]
