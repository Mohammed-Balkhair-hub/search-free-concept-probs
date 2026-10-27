"""Direction estimators: the closed-form `mm`, `lw`, `oas` (Task T05) and the shared interface.

    from probepipe.directions import get_estimator
    direction = get_estimator("lw", cfg).fit(acts, labels, item_ids, seed)
    scores = direction.score(other_acts)

T08 registers its baselines with `register_estimator`.
"""

from omegaconf import DictConfig

from probepipe.directions.base import Direction, DirectionError, DirectionEstimator, FitParts
from probepipe.directions.closed_form import LedoitWolfLDA, MassMean, OASLDA

_REGISTRY: dict[str, type[DirectionEstimator]] = {
    MassMean.name: MassMean,
    LedoitWolfLDA.name: LedoitWolfLDA,
    OASLDA.name: OASLDA,
}


def register_estimator(estimator: type[DirectionEstimator]) -> None:
    """Make an estimator class available to `get_estimator` by its `name`."""
    if not estimator.name:
        raise DirectionError("an estimator needs a name")
    _REGISTRY[estimator.name] = estimator


def get_estimator(name: str, cfg: DictConfig) -> DirectionEstimator:
    """A configured estimator by its Section 3.5 name."""
    if name not in {str(item) for item in cfg.directions.names}:
        raise DirectionError(f"{name} is not in directions.names")
    if name not in _REGISTRY:
        raise DirectionError(f"{name} is not implemented yet")
    return _REGISTRY[name](cfg)


def available_estimators() -> list[str]:
    """Names of the estimators registered so far."""
    return sorted(_REGISTRY)


__all__ = [
    "Direction",
    "DirectionError",
    "DirectionEstimator",
    "FitParts",
    "LedoitWolfLDA",
    "MassMean",
    "OASLDA",
    "available_estimators",
    "get_estimator",
    "register_estimator",
]
