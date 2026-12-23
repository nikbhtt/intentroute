"""Tune per-intent confidence thresholds to a precision target, then route."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .data import Example
from .model import IntentModel, Prediction

FORMAT = "intentroute-policy/1"
DEFAULT_KEYWORDS = ["lawyer", "court", "chargeback", "fraud", "police", "legal notice"]


@dataclass
class IntentThreshold:
    threshold: float | None  # None: this intent never reaches the target, always hand off
    val_precision: float | None
    val_coverage: float
    support: int


@dataclass
class Policy:
    target_precision: float
    min_margin: float
    always_human: list[str] = field(default_factory=list)
    escalation_keywords: list[str] = field(default_factory=lambda: list(DEFAULT_KEYWORDS))
    thresholds: dict[str, IntentThreshold] = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "format": FORMAT,
            "target_precision": self.target_precision,
            "min_margin": self.min_margin,
            "always_human": self.always_human,
            "escalation_keywords": self.escalation_keywords,
            "thresholds": {k: vars(v) for k, v in sorted(self.thresholds.items())},
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Policy":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("format") != FORMAT:
            raise ValueError(f"{path}: not an intentroute policy file")
        return cls(
            target_precision=float(raw["target_precision"]),
            min_margin=float(raw["min_margin"]),
            always_human=list(raw.get("always_human", [])),
            escalation_keywords=list(raw.get("escalation_keywords", [])),
            thresholds={k: IntentThreshold(**v) for k, v in raw["thresholds"].items()},
        )


def tune_thresholds(
    preds: list[Prediction],
    gold: list[str],
    intents: list[str],
    target: float,
    min_support: int = 5,
) -> dict[str, IntentThreshold]:
    """Per intent, the lowest confidence cut whose auto-routed precision meets target.

    Only predictions that would be routed to the intent count towards its
    precision. A cut must keep at least ``min_support`` validation messages, so a
    threshold is never set on two lucky examples.
    """
    if not 0 < target <= 1:
        raise ValueError("target precision must be in (0, 1]")
    out: dict[str, IntentThreshold] = {}
    for intent in intents:
        support = sum(1 for g in gold if g == intent)
        scored = sorted(
            ((p.confidence, g == intent) for p, g in zip(preds, gold) if p.intent == intent),
            key=lambda x: -x[0],
        )
        best: tuple[float, float, int] | None = None
        correct = 0
        for n, (conf, ok) in enumerate(scored, start=1):
            correct += ok
            # only cut between distinct confidence values
            if n < len(scored) and scored[n][0] == conf:
                continue
            prec = correct / n
            if n >= min_support and prec >= target:
                best = (conf, prec, correct)
        if best is None:
            out[intent] = IntentThreshold(None, None, 0.0, support)
        else:
            conf, prec, correct = best
            out[intent] = IntentThreshold(
                round(conf, 4), round(prec, 4),
                round(correct / support, 4) if support else 0.0, support,
            )
    return out


def build_policy(
    model: IntentModel,
    val: list[Example],
    target: float = 0.95,
    min_margin: float = 0.15,
    always_human: list[str] | None = None,
    keywords: list[str] | None = None,
    min_support: int = 5,
) -> Policy:
    preds = model.predict([r.text for r in val])
    th = tune_thresholds(preds, [r.intent for r in val], model.intents, target, min_support)
    return Policy(
        target_precision=target,
        min_margin=min_margin,
        always_human=sorted(always_human or []),
        escalation_keywords=list(DEFAULT_KEYWORDS if keywords is None else keywords),
        thresholds=th,
    )


@dataclass
class Decision:
    text: str
    intent: str
    confidence: float
    action: str  # "auto" or "handoff"
    reason: str
    queue: str


def _keyword_hit(text: str, keywords: list[str]) -> str | None:
    low = text.lower()
    for kw in keywords:
        if re.search(r"(?<!\w)" + re.escape(kw.lower()) + r"(?!\w)", low):
            return kw
    return None


def decide(text: str, pred: Prediction, policy: Policy) -> Decision:
    def d(action: str, reason: str, queue: str) -> Decision:
        return Decision(text, pred.intent, round(pred.confidence, 4), action, reason, queue)

    kw = _keyword_hit(text, policy.escalation_keywords)
    if kw:
        return d("handoff", f"escalation keyword '{kw}'", "priority-human")
    if pred.intent in policy.always_human:
        return d("handoff", "sensitive intent", "priority-human")
    th = policy.thresholds.get(pred.intent)
    if th is None or th.threshold is None:
        return d("handoff", "intent never meets the precision target", "human")
    if pred.confidence < th.threshold:
        return d("handoff", f"low confidence {pred.confidence:.3f} < {th.threshold:.3f}", "human")
    if pred.margin < policy.min_margin:
        return d("handoff", f"ambiguous: close to {pred.runner_up}", "human")
    return d("auto", "confident", pred.intent)


def route(model: IntentModel, policy: Policy, texts: list[str]) -> list[Decision]:
    return [decide(t, p, policy) for t, p in zip(texts, model.predict(texts))]
