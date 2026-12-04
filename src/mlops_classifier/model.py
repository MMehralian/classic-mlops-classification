"""Model definition: a leakage-safe scikit-learn Pipeline.

Scaling lives *inside* the Pipeline rather than being applied to the data
beforehand. That is what makes the preprocessing leakage-safe: ``fit`` computes
the scaler statistics from the training rows only, and every later ``predict``
reuses those stored statistics. Serving therefore applies exactly the
transformation that training derived.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SCALER_STEP = "scaler"
CLASSIFIER_STEP = "classifier"


@dataclass(frozen=True, slots=True)
class ModelParams:
    """Hyperparameters for the logistic regression classifier.

    ``c`` is scikit-learn's ``C`` (inverse regularisation strength), renamed to
    keep the field lower-case; it is mapped back when the estimator is built.
    """

    c: float = 1.0
    class_weight: str | None = None
    solver: str = "lbfgs"
    max_iter: int = 1000

    def as_dict(self) -> dict[str, object]:
        """Flat representation for MLflow parameter logging."""
        return asdict(self)


# Candidate configurations evaluated against the validation split. Kept small and
# explicit rather than using GridSearchCV, because the project already defines a
# dedicated validation split and cross-validation would reshuffle it.
CANDIDATE_PARAMS: tuple[ModelParams, ...] = tuple(
    ModelParams(c=c, class_weight=class_weight)
    for c in (0.01, 0.1, 1.0, 10.0)
    for class_weight in (None, "balanced")
)


def build_pipeline(params: ModelParams, *, random_seed: int) -> Pipeline:
    """Build an unfitted scaling-plus-logistic-regression pipeline."""
    return Pipeline(
        [
            (SCALER_STEP, StandardScaler()),
            (
                CLASSIFIER_STEP,
                # `penalty` is deliberately left at its default: scikit-learn
                # deprecated the argument in 1.8 and removes it in 1.10. The
                # default is L2, which is the only penalty lbfgs supports.
                LogisticRegression(
                    C=params.c,
                    class_weight=params.class_weight,
                    solver=params.solver,
                    max_iter=params.max_iter,
                    random_state=random_seed,
                ),
            ),
        ]
    )
