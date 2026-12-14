"""Настройки обучения, проверки качества и выбора цены."""
from typing import NamedTuple

SEED = 42
CV_FOLDS = 5
BATCH_SIZE = 256

LOGISTIC_PARAMS = {
    "solver": "liblinear",
    "tol": 1e-6,
    "max_iter": 1000,
    "random_state": SEED,
}


class ModelConfig(NamedTuple):
    features: str
    min_frequency: int = 3
    C: float = 1.0


DEFAULT_CONFIG = ModelConfig("intent")
V3_CONFIG = ModelConfig("chars")
CONFIGS = (
    ModelConfig("context"),
    V3_CONFIG,
    ModelConfig("chars", C=0.2),
    ModelConfig("chars", C=4.0),
    ModelConfig("chars", min_frequency=8),
)


POLICY = {
    "Goods": (0.25, -0.5),
    "Realty": (0.5, -0.5),
    "Services": (0.25, -1.5),
    "Transport": (0.5, 0.0),
}
