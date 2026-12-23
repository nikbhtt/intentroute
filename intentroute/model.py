"""TF-IDF (word + character n-grams) with multinomial logistic regression."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import inspect

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .data import Example

FORMAT = "intentroute-model/1"


@dataclass
class Prediction:
    intent: str
    confidence: float
    runner_up: str
    margin: float
    probs: dict[str, float]


def _logreg(c: float, seed: int) -> LogisticRegression:
    # scikit-learn 1.10 deprecates C in favour of alpha = 1 / C.
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1.0 / c, max_iter=2000, random_state=seed)
    return LogisticRegression(C=c, max_iter=2000, random_state=seed)


class IntentModel:
    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline

    @classmethod
    def train(cls, rows: list[Example], c: float = 4.0, seed: int = 0) -> "IntentModel":
        labels = {r.intent for r in rows}
        if len(labels) < 2:
            raise ValueError("need at least two intents to train")
        feats = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])
        pipe = Pipeline([
            ("features", feats),
            ("clf", _logreg(c, seed)),
        ])
        pipe.fit([r.text for r in rows], [r.intent for r in rows])
        return cls(pipe)

    @property
    def intents(self) -> list[str]:
        return [str(x) for x in self.pipeline.classes_]

    def predict(self, texts: list[str]) -> list[Prediction]:
        probs = self.pipeline.predict_proba(texts)
        classes = self.intents
        out = []
        for row in probs:
            order = np.argsort(row)[::-1]
            top, second = int(order[0]), int(order[1])
            out.append(Prediction(
                intent=classes[top],
                confidence=float(row[top]),
                runner_up=classes[second],
                margin=float(row[top] - row[second]),
                probs={c: round(float(p), 4) for c, p in zip(classes, row)},
            ))
        return out

    def save(self, path: str | Path) -> None:
        joblib.dump({"format": FORMAT, "pipeline": self.pipeline}, path)

    @classmethod
    def load(cls, path: str | Path) -> "IntentModel":
        # joblib uses pickle: only load model files you produced yourself.
        obj = joblib.load(path)
        if not isinstance(obj, dict) or obj.get("format") != FORMAT:
            raise ValueError(f"{path}: not an intentroute model file")
        return cls(obj["pipeline"])
