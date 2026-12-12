"""scikit-learn estimator contract checks.

Two generic checks do not apply to this estimator: no fixed single-pair TSP
model is guaranteed to pass the synthetic-data accuracy threshold, and
``transform`` intentionally encodes votes as int8 rather than preserving the
input float dtype.
"""

from __future__ import annotations

import os

from tspfs import TSPClassifier


def test_sklearn_estimator_checks() -> None:
    # Some development environments enable sklearn's array API dispatch
    # globally; its test helpers then require SciPy's corresponding opt-in.
    os.environ.setdefault("SCIPY_ARRAY_API", "1")
    from sklearn.utils.estimator_checks import check_estimator

    check_estimator(
        TSPClassifier(),
        expected_failed_checks={
            "check_classifiers_train": (
                "A fixed single-pair TSP model is not guaranteed to meet the generic "
                "synthetic-data accuracy threshold."
            ),
            "check_transformer_preserve_dtypes": (
                "transform intentionally returns int8 pair-vote features."
            ),
        },
    )
