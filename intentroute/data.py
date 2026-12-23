"""Load labelled support messages and build a synthetic sample set.

The synthetic generator exists so the repo runs end to end without any real
customer data. Swap in your own CSV (columns: text,intent) for real use.
"""
from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Example:
    text: str
    intent: str


class DataError(ValueError):
    pass


def load_csv(path: str | Path) -> list[Example]:
    rows: list[Example] = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or not {"text", "intent"} <= set(reader.fieldnames):
            raise DataError(f"{path}: expected columns 'text' and 'intent'")
        for i, row in enumerate(reader, start=2):
            text = (row.get("text") or "").strip()
            intent = (row.get("intent") or "").strip()
            if not text or not intent:
                raise DataError(f"{path}:{i}: empty text or intent")
            rows.append(Example(text, intent))
    if not rows:
        raise DataError(f"{path}: no rows")
    return rows


def write_csv(path: str | Path, rows: list[Example]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["text", "intent"])
        for r in rows:
            w.writerow([r.text, r.intent])


_TEMPLATES: dict[str, list[str]] = {
    "refund_request": [
        "I want a refund for order {order}",
        "please refund my money, the {item} was not what I expected",
        "how long does a refund take for {order}",
        "you charged me twice, I need the extra payment back",
        "return the amount for the {item} I sent back last week",
        "refund status? I returned the {item} on {day}",
    ],
    "order_status": [
        "where is my order {order}",
        "my {item} has not arrived yet, can you check",
        "tracking for {order} has not updated since {day}",
        "when will the {item} be delivered",
        "order {order} says shipped but no movement",
        "is my package still coming? ordered on {day}",
    ],
    "password_reset": [
        "I can't log in, forgot my password",
        "the reset link you sent has expired",
        "locked out of my account after too many attempts",
        "password reset email never arrives",
        "how do I change my password",
        "login says invalid credentials but I am sure it is right",
    ],
    "cancel_subscription": [
        "cancel my subscription please",
        "I want to stop the monthly plan before the next charge",
        "how do I end my membership",
        "please do not renew my plan on {day}",
        "turn off auto renewal for my account",
        "I no longer need the premium plan, cancel it",
    ],
    "address_change": [
        "change the delivery address for {order}",
        "I moved, please update my shipping address",
        "can I send order {order} to my office instead",
        "wrong pin code on my order, need to fix the address",
        "update address before the {item} ships",
        "deliver {order} to a different city please",
    ],
    "product_bug": [
        "the app crashes when I open the cart",
        "checkout button does nothing on my phone",
        "the {item} page shows an error 500",
        "app freezes after the latest update",
        "I get a blank screen when I try to pay",
        "search results are empty even for {item}",
    ],
    "legal_complaint": [
        "I will take this to consumer court if not resolved",
        "my lawyer will contact you about order {order}",
        "this is fraud, I am filing a police complaint",
        "I am raising a chargeback with my bank",
        "you leaked my personal data, I want it deleted under the law",
        "formal legal notice regarding the {item} I bought",
    ],
}

_FILL = {
    "order": ["#48213", "#55102", "#61877", "AB-3391", "#70214", "ZX-1180"],
    "item": ["blender", "headphones", "shoes", "phone case", "kettle", "jacket"],
    "day": ["Monday", "the 3rd", "last Friday", "12 Dec", "yesterday", "Sunday"],
}
_PREFIX = ["", "", "hi, ", "hello team, ", "urgent: ", "pls help - ", "sir, "]
_SUFFIX = ["", "", " thanks", " asap", "!!", " please reply", " ?"]


def _typo(rng: random.Random, text: str) -> str:
    if len(text) < 8 or rng.random() > 0.25:
        return text
    i = rng.randrange(1, len(text) - 1)
    return text[:i] + text[i + 1] + text[i] + text[i + 2:]


def synthetic(n_per_intent: int, seed: int = 0) -> list[Example]:
    """Deterministic synthetic messages with prefixes, suffixes and typos."""
    rng = random.Random(seed)
    out: list[Example] = []
    for intent, templates in _TEMPLATES.items():
        for _ in range(n_per_intent):
            t = rng.choice(templates)
            text = t.format(**{k: rng.choice(v) for k, v in _FILL.items()})
            text = rng.choice(_PREFIX) + _typo(rng, text) + rng.choice(_SUFFIX)
            out.append(Example(text, intent))
    rng.shuffle(out)
    return out


def ambiguous(seed: int = 0) -> list[Example]:
    """Messages that mix two intents. Labelled with the intent a human picked."""
    rng = random.Random(seed)
    pairs = [
        ("cancel my plan and refund the last charge", "cancel_subscription"),
        ("order never arrived so I want my money back", "refund_request"),
        ("app crashed during payment and now I was charged twice", "refund_request"),
        ("change address or just cancel the order", "address_change"),
        ("cannot log in to cancel my subscription", "password_reset"),
        ("where is my refund, I will go to court", "legal_complaint"),
        ("tracking page gives error 500", "product_bug"),
        ("update my address, the app keeps crashing", "address_change"),
    ]
    rows = [Example(t, i) for t, i in pairs]
    rng.shuffle(rows)
    return rows
