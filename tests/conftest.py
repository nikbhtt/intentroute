import pytest

from intentroute.data import ambiguous, synthetic
from intentroute.model import IntentModel
from intentroute.policy import build_policy


@pytest.fixture(scope="session")
def model():
    return IntentModel.train(synthetic(30, seed=11))


@pytest.fixture(scope="session")
def val():
    return synthetic(15, seed=12) + ambiguous(seed=12)


@pytest.fixture(scope="session")
def policy(model, val):
    return build_policy(model, val, target=0.95, always_human=["legal_complaint"])
