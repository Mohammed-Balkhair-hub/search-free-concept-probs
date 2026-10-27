"""Logistic baselines `cvlr` and `copylr` (Task T08).

Importing this package registers both with `probepipe.directions`, so
`get_estimator("cvlr", cfg)` works after `import probepipe.baselines`.
"""

from probepipe.baselines.files import cv_grid_path, load_model, model_path, save_model, write_cv_grid
from probepipe.baselines.logistic import (
    CV_GRID_COLUMNS,
    RAW,
    ZSCORE,
    CopiedLogistic,
    CrossValidatedLogistic,
)
from probepipe.directions import register_estimator

register_estimator(CrossValidatedLogistic)
register_estimator(CopiedLogistic)

__all__ = [
    "CV_GRID_COLUMNS",
    "RAW",
    "ZSCORE",
    "CopiedLogistic",
    "CrossValidatedLogistic",
    "cv_grid_path",
    "load_model",
    "model_path",
    "save_model",
    "write_cv_grid",
]
