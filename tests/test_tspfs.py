"""Regression + functional tests for TSPClassifier.

Golden values were captured from the pre-simplification implementation; any
behavioral drift in predict / decision_function / transform is a regression.
"""

from __future__ import annotations

import numpy as np
import pytest

from tspfs import TSPClassifier, TSPError

_OVR_PRED = [
    0,
    0,
    0,
    1,
    2,
    1,
    0,
    3,
    1,
    2,
    2,
    1,
    3,
    3,
    2,
    0,
    2,
    1,
    2,
    0,
    1,
    0,
    0,
    2,
    0,
    2,
    0,
    0,
    0,
    0,
    0,
    2,
    0,
    3,
    0,
    1,
    2,
    0,
    1,
    3,
    0,
    2,
    0,
    1,
    3,
    0,
    0,
    2,
    1,
    0,
    0,
    3,
    2,
    1,
    1,
    0,
    0,
    0,
    2,
    0,
]
_OVO_PRED = [
    3,
    3,
    0,
    1,
    0,
    1,
    2,
    3,
    1,
    0,
    0,
    1,
    3,
    3,
    2,
    0,
    2,
    1,
    2,
    0,
    1,
    1,
    0,
    2,
    2,
    2,
    3,
    3,
    1,
    1,
    0,
    2,
    0,
    3,
    1,
    1,
    2,
    0,
    1,
    2,
    3,
    3,
    3,
    3,
    0,
    1,
    1,
    2,
    1,
    0,
    0,
    3,
    2,
    1,
    1,
    0,
    1,
    1,
    2,
    0,
]
_BIN_PRED = [
    0,
    0,
    0,
    1,
    1,
    1,
    0,
    1,
    1,
    0,
    1,
    0,
    1,
    0,
    0,
    1,
    1,
    0,
    0,
    1,
    1,
    1,
    1,
    1,
    0,
    0,
    0,
    0,
    1,
    1,
    0,
    1,
    1,
    1,
    0,
    1,
    1,
    0,
    1,
    0,
]


@pytest.fixture(scope="module")
def multiclass_data():
    rng = np.random.RandomState(0)
    X = rng.rand(60, 12)
    y = rng.randint(0, 4, size=60)
    # Reproduce the exact RNG draw order used to capture the golden values.
    Xb = rng.rand(40, 8)
    yb = rng.randint(0, 2, size=40)
    return X, y, Xb, yb


@pytest.mark.parametrize("multiclass,golden", [("ovr", _OVR_PRED), ("ovo", _OVO_PRED)])
def test_multiclass_predict_regression(multiclass_data, multiclass, golden):
    X, y, _, _ = multiclass_data
    clf = TSPClassifier(n_pairs=3, multiclass=multiclass).fit(X, y)
    assert clf.predict(X).tolist() == golden


def test_binary_predict_regression(multiclass_data):
    _, _, Xb, yb = multiclass_data
    clf = TSPClassifier(n_pairs=3).fit(Xb, yb)
    assert clf.predict(Xb).tolist() == _BIN_PRED
    assert round(float(clf.decision_function(Xb).sum()), 6) == 1.666667


@pytest.mark.parametrize(
    "multiclass,dec_sum,trans_sum,trans_cols",
    [("ovr", 116.666667, 350, 12), ("ovo", 360.0, 529, 18)],
)
def test_multiclass_shapes_regression(multiclass_data, multiclass, dec_sum, trans_sum, trans_cols):
    X, y, _, _ = multiclass_data
    clf = TSPClassifier(n_pairs=3, multiclass=multiclass).fit(X, y)
    dec = clf.decision_function(X)
    trans = clf.transform(X)
    assert dec.shape == (60, 4)
    assert round(float(dec.sum()), 6) == dec_sum
    assert trans.shape == (60, trans_cols)
    assert int(trans.sum()) == trans_sum
    assert trans.dtype == np.int8


def test_fit_transform_matches_fit_then_transform(multiclass_data):
    X, y, _, _ = multiclass_data
    a = TSPClassifier(n_pairs=3, multiclass="ovo").fit(X, y).transform(X)
    b = TSPClassifier(n_pairs=3, multiclass="ovo").fit_transform(X, y)
    np.testing.assert_array_equal(a, b)


def test_n_pairs_auto_runs(multiclass_data):
    _, _, Xb, yb = multiclass_data
    clf = TSPClassifier(n_pairs="auto", max_pairs=3).fit(Xb, yb)
    assert clf.k_ in {1, 3}
    assert clf.predict(Xb).shape == (40,)


@pytest.mark.parametrize(
    "kwargs,exc",
    [
        ({"n_pairs": 2}, ValueError),
        ({"n_pairs": 1.5}, TypeError),
        ({"n_pairs": True}, TypeError),
        ({"n_pairs": "bogus"}, TypeError),
        ({"n_pairs": np.array([1])}, TypeError),
        ({"max_pairs": 0}, ValueError),
        ({"max_pairs": True}, TypeError),
        ({"max_pairs": 1.5}, TypeError),
        ({"multiclass": "bogus"}, ValueError),
        ({"multiclass": []}, TypeError),
        ({"exact_pairs": "yes"}, TypeError),
        ({"max_features": 1}, ValueError),
        ({"max_features": True}, TypeError),
        ({"max_features": 2.5}, TypeError),
        ({"max_features": "10"}, TypeError),
    ],
)
def test_parameter_validation(multiclass_data, kwargs, exc):
    X, y, _, _ = multiclass_data
    with pytest.raises(exc) as exc_info:
        TSPClassifier(**kwargs).fit(X, y)
    assert isinstance(exc_info.value, TSPError)


def test_numpy_scalar_parameters(multiclass_data):
    X, y, _, _ = multiclass_data
    clf = TSPClassifier(
        n_pairs=np.int64(1),
        max_pairs=np.int64(3),
        exact_pairs=np.bool_(True),
        max_features=np.int64(4),
    ).fit(X, y)
    assert clf.k_.tolist() == [1, 1, 1, 1]


def test_ovo_decision_function_matches_predict(multiclass_data):
    X, y, _, _ = multiclass_data
    clf = TSPClassifier(n_pairs=3, multiclass="ovo").fit(X, y)
    score_pred = clf.classes_[np.argmax(clf.decision_function(X), axis=1)]
    np.testing.assert_array_equal(clf.predict(X), score_pred)


def test_n_pairs_auto_uses_cv_candidate_set_for_final_fit():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(16, 8))
    y = np.arange(16) % 2

    clf = TSPClassifier(n_pairs="auto", max_pairs=3, max_features=2).fit(X, y)

    # Shared max-k CV selects k=1. The final fit must use the same six
    # candidates as those CV fits and return the first pair from that ranking.
    reference = TSPClassifier(n_pairs=3, max_features=2).fit(X, y)
    assert clf.k_ == 1
    np.testing.assert_array_equal(clf.candidate_features_, reference.candidate_features_)
    np.testing.assert_array_equal(clf.pairs_, reference.pairs_[:1])
    assert clf.candidate_features_.size == 6


def test_readme_quick_start():
    X = np.array(
        [
            [2.0, 3.0, 1.0, 4.0],
            [2.0, 3.0, 1.0, 4.0],
            [3.0, 2.0, 4.0, 1.0],
            [3.0, 2.0, 4.0, 1.0],
        ]
    )
    y = np.array([0, 0, 1, 1])
    clf = TSPClassifier(n_pairs=1, exact_pairs=True).fit(X, y)
    np.testing.assert_array_equal(clf.predict(X), y)
    np.testing.assert_array_equal(clf.pairs_, [[2, 3]])
    np.testing.assert_array_equal(clf.delta_, [1.0])
    np.testing.assert_array_equal(clf.gamma_, [6.0])
