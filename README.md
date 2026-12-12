# tspfs

[![CI](https://github.com/odinokov/tsp-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/odinokov/tsp-classifier/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Typed](https://img.shields.io/badge/typed-mypy%20strict-blue)](pyproject.toml)

![tspfs pipeline](docs/images/tspfs.png)

`tspfs` is a scikit-learn compatible implementation of Top-Scoring
Pairs (TSP/k-TSP) classifiers for gene expression and other high-dimensional
biological matrices. The main estimator is `TSPClassifier`.

## When To Use TSP

Top-Scoring Pairs is a rule-based classifier for high-dimensional data where
the relative order of features within each sample is informative. Instead of
learning weights on absolute feature values, it searches for feature pairs
`(i, j)` whose ordering, such as `x_i < x_j`, differs strongly between classes.
A k-TSP model selects an odd number of high-scoring, non-overlapping pairs and
predicts by majority vote across those pair rules.

This makes TSP useful for gene expression, proteomics, metabolomics, NDR scores,
and other same-scale biological matrices where simple, interpretable, robust
within-sample comparisons are preferred over black-box models. It is especially
appropriate when the number of features is large, the number of samples is
modest, and absolute values may be affected by normalization or batch effects.

TSP is not suitable when features are not meaningfully comparable within a
sample, when predictive signal depends mainly on absolute magnitude rather than
relative ordering, or when the goal is calibrated probabilities rather than
transparent decision rules.

```text
X.shape == (n_samples, n_features)
```

Rows are samples or cells. Columns are features whose values are comparable
within each sample, such as genes from one expression matrix, proteins or
metabolites from one normalized panel, NDR scores, or other same-scale
assay-derived features.

## Install

From this checkout:

```bash
pip install .
```

From GitHub:

```bash
pip install git+https://github.com/odinokov/tsp-classifier.git
```

For development (includes test, lint, type-check, and build tools):

```bash
pip install -e ".[dev]"
```

Core dependencies:

```bash
pip install numpy numba scikit-learn
```

Optional packages used in persistence examples:

```bash
pip install skops joblib
```

## Quick Start

```python
import numpy as np
from tspfs import TSPClassifier

X = np.array(
    [
        [2.0, 3.0, 1.0, 4.0],
        [2.0, 3.0, 1.0, 4.0],
        [3.0, 2.0, 4.0, 1.0],
        [3.0, 2.0, 4.0, 1.0],
    ]
)
y = np.array([0, 0, 1, 1])

clf = TSPClassifier(n_pairs=1, exact_pairs=True)
clf.fit(X, y)

print(clf.predict(X))
print(clf.pairs_)
print(clf.delta_)
print(clf.gamma_)
```

Expected output:

```text
[0 0 1 1]
[[2 3]]
[1.]
[6.]
```

## API

```python
TSPClassifier(
    n_pairs=1,
    *,
    max_pairs=10,
    cv=None,
    multiclass="ovr",
    exact_pairs=False,
    max_features=512,
)
```

Parameters:

- `n_pairs`: positive odd integer, or `"auto"`. `1` is the single-pair TSP
  classifier. `"auto"` selects k by cross-validation.
- `max_pairs`: maximum k considered when `n_pairs="auto"`. Candidate k values
  are odd values up to this limit.
- `cv`: optional scikit-learn CV splitter or integer fold count for
  `n_pairs="auto"`. Default `None` uses leave-one-out cross-validation.
- `multiclass`: `"ovr"` for one-vs-rest or `"ovo"` for one-vs-one multiclass
  decomposition.
- `exact_pairs`: controls whether feature screening is allowed.
  - `True`: retain all input features and score every possible feature pair.
    `max_features` is ignored.
  - `False`: construct the candidate feature set using `max_features`. If
    `max_features=None` or `max_features >= n_features`, no screening is
    performed and all feature pairs are scored.
- `max_features`: requested candidate-feature limit when `exact_pairs=False`.
  An integer smaller than `n_features` enables rank-based screening. For fixed
  `k`, the actual candidate count is `min(n_features, max(max_features, 2 * k))`,
  ensuring that enough features remain to select `k` disjoint pairs. With
  `n_pairs="auto"`, screening instead uses the largest odd `k` permitted by
  `max_pairs` and the feature count, so cross-validation and the final fit use
  the same candidate set. `None` disables screening and is computationally
  equivalent to `exact_pairs=True`.

Learned attributes for binary models:

- `pairs_`: selected feature-index pairs, shape `(k, 2)`.
- `directions_`: selected comparison direction per pair.
- `delta_`: primary TSP score for each selected pair.
- `gamma_`: rank-difference tie-break score for each selected pair.
- `k_`: selected number of pairs.
- `candidate_features_`: feature indices retained for pair scoring. Contains all
  feature indices when screening is disabled.

Binary submodels are stored in `estimators_`, and their class tasks in
`tasks_`. Binary fits store a single submodel there; multiclass fits store one
per one-vs-rest or one-vs-one task.

### Errors

Invalid parameters or data raise `TSPValueError` / `TSPTypeError`, both of which
subclass the matching built-in (`ValueError` / `TypeError`) and the package base
`TSPError`. Existing `except ValueError`/`except TypeError` handlers keep working;
catch `tspfs.TSPError` to handle any tspfs-specific error.

## Scoring Modes

Two modes control how many feature pairs are scored:

| Mode | Set | What happens | Use when |
| --- | --- | --- | --- |
| Exhaustive | `exact_pairs=True` | Scores all `p * (p - 1) / 2` pairs. `max_features` is ignored. | Moderate feature counts; you want an exact scan. |
| Screened (fast) | `exact_pairs=False, max_features=N` | Keeps `min(p, max(N, 2 * k))` top features for fixed `k`, then scores all pairs among them. | High-dimensional matrices. |

`exact_pairs=False, max_features=None` disables screening and is identical to `exact_pairs=True`.

### Exhaustive Scoring

```python
clf = TSPClassifier(n_pairs=3, exact_pairs=True)
clf.fit(X_train, y_train)

print(clf.pairs_)
print(clf.delta_)
print(clf.gamma_)
```

### Fast Candidate-Screened Scoring

The default for larger expression matrices. For fixed `k`, the model retains
`min(p, max(max_features, 2 * k))` candidate features, then scores every pair
among those retained features. With `n_pairs="auto"`, `k` in this formula is the
largest available candidate value, keeping screening consistent between the CV
folds and final fit.

```python
clf = TSPClassifier(
    n_pairs=3,
    exact_pairs=False,
    max_features=1000,
)
clf.fit(X_train, y_train)

print(clf.candidate_features_)
print(clf.pairs_)
```

## Choosing k

Let the model choose k by cross-validation within a ceiling. `max_pairs` is the
largest odd k the estimator may select; it is not a universal recommended value.
Choose the ceiling from a compute or interpretability budget, or tune it in an
outer validation loop.

```python
k_ceiling = 9

clf = TSPClassifier(n_pairs="auto", max_pairs=k_ceiling, cv=5)
clf.fit(X_train, y_train)

print("selected k:", clf.k_)
print("selected pairs:", clf.pairs_)
```

Or use a scikit-learn splitter:

```python
from sklearn.model_selection import StratifiedKFold
from tspfs import TSPClassifier

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
k_ceiling = 9

clf = TSPClassifier(
    n_pairs="auto",
    max_pairs=k_ceiling,
    cv=cv,
    exact_pairs=True,
)
clf.fit(X_train, y_train)
```

For a dataset-level benchmark, tune `max_pairs` outside the estimator, then let
`n_pairs="auto"` choose k inside each fit.

## Multiclass Classification

One-vs-rest:

```python
clf = TSPClassifier(n_pairs=1, multiclass="ovr")
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
scores = clf.decision_function(X_test)
```

One-vs-one:

```python
clf = TSPClassifier(n_pairs=1, multiclass="ovo")
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
pair_vote_features = clf.transform(X_test)
```

For `C` classes, one-vs-one trains `C * (C - 1) / 2` binary TSP models.
OvO `decision_function(X)` returns the combined per-class vote-and-margin scores
used by `predict(X)`, so taking the highest-scoring class matches `predict(X)`.

## Use With scikit-learn

```python
from sklearn.model_selection import cross_val_score
from tspfs import TSPClassifier

clf = TSPClassifier(n_pairs=1, exact_pairs=True)
scores = cross_val_score(clf, X, y, cv=5)

print(scores.mean())
```

`transform(X)` returns pair-vote features:

```python
clf.fit(X_train, y_train)
pair_votes = clf.transform(X_test)
print(pair_votes.shape)
```

## Using Scores To Choose Top Features

TSP is pairwise. The primary output is a ranked set of feature pairs rather than
a univariate feature list.

Use scores this way:

- `delta_`: primary discriminative score. Larger is better.
- `gamma_`: secondary score used to break ties among pairs with equal `delta_`.
- `pairs_`: feature indices selected for the fitted classifier.
- `n_pairs="auto"`: preferred way to choose model size by validation.

### Inspect Pair-Level Scores

```python
clf = TSPClassifier(n_pairs=5, exact_pairs=True).fit(X_train, y_train)

for rank, ((i, j), delta, gamma) in enumerate(
    zip(clf.pairs_, clf.delta_, clf.gamma_),
    start=1,
):
    print(
        {
            "rank": rank,
            "feature_i": int(i),
            "feature_j": int(j),
            "delta": float(delta),
            "gamma": float(gamma),
        }
    )
```

### Get The Selected Feature Set

```python
import numpy as np

top_features = np.unique(clf.pairs_.ravel())
print(top_features)
```

With feature names (here `expression_matrix` is your pandas DataFrame of
training features):

```python
feature_names = np.asarray(expression_matrix.columns)
print(feature_names[top_features])
```

### Rank Selected Features By Their Best Pair Score

This converts selected pairs into a feature-level summary by assigning each
feature its best pair score.

```python
import numpy as np

def rank_selected_features(clf, n_features):
    best_delta = np.full(n_features, -np.inf)
    best_gamma = np.full(n_features, -np.inf)
    support = np.zeros(n_features, dtype=int)

    for (i, j), delta, gamma in zip(clf.pairs_, clf.delta_, clf.gamma_):
        i = int(i)
        j = int(j)
        delta = float(delta)
        gamma = float(gamma)

        for feature_idx in (i, j):
            support[feature_idx] += 1
            if delta > best_delta[feature_idx] or (
                delta == best_delta[feature_idx]
                and gamma > best_gamma[feature_idx]
            ):
                best_delta[feature_idx] = delta
                best_gamma[feature_idx] = gamma

    selected = np.flatnonzero(support)
    order = np.lexsort(
        (
            selected,
            -best_gamma[selected],
            -best_delta[selected],
            -support[selected],
        )
    )
    return selected[order], best_delta[selected][order], best_gamma[selected][order]


features, deltas, gammas = rank_selected_features(clf, X_train.shape[1])

for feature_idx, delta, gamma in zip(features, deltas, gammas):
    print(f"feature_{feature_idx}: best Delta={delta:.3f}, best Gamma={gamma:.3f}")
```

Interpret this as a reporting summary. The pair rules remain the actual model.

### Rank Features Across Multiclass Models

```python
import numpy as np

def rank_multiclass_features(clf, n_features):
    best_delta = np.full(n_features, -np.inf)
    best_gamma = np.full(n_features, -np.inf)
    support = np.zeros(n_features, dtype=int)

    for model in clf.estimators_:
        for (i, j), delta, gamma in zip(model.pairs, model.delta, model.gamma):
            i = int(i)
            j = int(j)
            delta = float(delta)
            gamma = float(gamma)

            for feature_idx in (i, j):
                support[feature_idx] += 1
                if delta > best_delta[feature_idx] or (
                    delta == best_delta[feature_idx]
                    and gamma > best_gamma[feature_idx]
                ):
                    best_delta[feature_idx] = delta
                    best_gamma[feature_idx] = gamma

    selected = np.flatnonzero(support)
    order = np.lexsort(
        (
            selected,
            -best_gamma[selected],
            -best_delta[selected],
            -support[selected],
        )
    )
    return selected[order]


# X_multi and y_multi are a multiclass feature matrix and label vector.
clf = TSPClassifier(n_pairs=3, multiclass="ovo").fit(X_multi, y_multi)
top_features = rank_multiclass_features(clf, X_multi.shape[1])
print(top_features[:20])
```

For multiclass models, `support` is useful because the same feature can appear
in several one-vs-one or one-vs-rest binary tasks.

## Save And Load Models

Always save the fitted model together with the feature names and package
versions used to train it. `TSPClassifier` stores feature indices, so preserving
the column order is essential.

### Recommended: `skops` For Safer Persistence

`skops` is designed for safer scikit-learn model persistence because it avoids
loading arbitrary pickle payloads by default.

In the snippets below, `feature_names` are your training column names and
`expression_matrix` is the new-data DataFrame scored at inference.

```python
# pip install skops

import json
import platform
from pathlib import Path

import numpy as np
import skops.io as sio
import sklearn
import tspfs
from tspfs import TSPClassifier

model_path = "tsp_model.skops"
metadata_path = "tsp_model_metadata.json"

clf = TSPClassifier(n_pairs="auto", max_pairs=9, cv=5).fit(X_train, y_train)
sio.dump(clf, model_path)

metadata = {
    "feature_names": list(map(str, feature_names)),
    "classes": list(map(str, clf.classes_)),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scikit_learn": sklearn.__version__,
    "tspfs": tspfs.__version__,
}
Path(metadata_path).write_text(json.dumps(metadata, indent=2))
```

Load only after reviewing trusted types:

```python
import json
from pathlib import Path

import skops.io as sio

unknown_types = sio.get_untrusted_types(file="tsp_model.skops")
# Review unknown_types before trusting them.
clf = sio.load("tsp_model.skops", trusted=unknown_types)

metadata = json.loads(Path("tsp_model_metadata.json").read_text())
expected_features = metadata["feature_names"]

X_new = expression_matrix.loc[:, expected_features].to_numpy(dtype=float)
y_pred = clf.predict(X_new)
```

### Trusted Internal Use: `joblib`

Use `joblib` only for files you trust. It is pickle-based and can execute
arbitrary code while loading malicious files.

```python
from joblib import dump, load

dump(clf, "tsp_model.joblib", compress=3)

# Only load from a trusted source.
clf = load("tsp_model.joblib")
```

Recommended persistence checklist:

- Save model and metadata together.
- Save feature names and enforce the same column order at inference.
- Pin package versions in `requirements.txt`, `pyproject.toml`, or an
  environment file.
- Do not load pickle/joblib files from untrusted sources.
- Prefer `skops` when model files cross trust boundaries.

## Algorithm Notes

For each feature pair `(i, j)`, TSP scores the strict within-sample ordering
event:

```text
x_i < x_j
```

The primary score is:

```text
Delta_ij = |P(x_i < x_j | class 1) - P(x_i < x_j | class 0)|
```

When pairs tie on `Delta`, `TSPClassifier` uses the rank-difference score:

```text
Gamma_ij = |mean( rank(x_i) - rank(x_j) | class 1 ) - mean( rank(x_i) - rank(x_j) | class 0 )|
```

where ranks are within-sample average ranks (ties broken by averaging).

Prediction uses majority vote over selected pair rules. k is odd to avoid vote
ties.

The expensive ranking and pair-scoring kernels are compiled with Numba and run
in parallel. That makes the classifier multi-threaded, but actual core usage
depends on Numba settings, workload size, and the available CPU resources; it
does not guarantee that every core will be saturated in every run.

`TSPClassifier` follows the usual scikit-learn estimator contract: `fit()`
mutates the estimator in place. Do not call `fit()` concurrently on the same
instance, and do not call `predict()`, `transform()`, or `decision_function()`
on an instance while another thread is fitting it. Concurrent read-only
prediction on an already fitted instance is supported by the implementation.
For parallel fitting, create one estimator instance per worker, for example with
`sklearn.base.clone`.

## Validation

Install the development dependencies, then run the complete quality gate:

```bash
pip install -e ".[dev]"
python -m pytest -q
python -m ruff format --check .
python -m ruff check .
python -m mypy
python -m build
```

The test suite includes scikit-learn's estimator contract checks. The generic
synthetic-data accuracy and transformer dtype-preservation checks are declared
as expected failures: fixed single-pair TSP has no generic accuracy guarantee,
and `transform()` intentionally returns `int8` vote features.

Run a direct import and prediction smoke test:

```bash
python3 -c "import numpy as np; from tspfs import TSPClassifier; X=np.array([[2.,3.,1.,4.],[2.,3.,1.,4.],[3.,2.,4.,1.],[3.,2.,4.,1.]]); y=np.array([0,0,1,1]); clf=TSPClassifier(n_pairs=1, exact_pairs=True).fit(X,y); print(clf.pairs_); print(clf.predict(X))"
```

## MiceProtein OpenML Example

`MiceProtein` is a useful real-data example for TSP because it contains 77
same-scale protein or protein-modification measurements from mouse cerebral
cortex. The ground truth is the experimental class label, combining genotype,
learning stimulation, and treatment.

```python
from sklearn.datasets import fetch_openml
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tspfs import TSPClassifier

mice = fetch_openml(name="miceprotein", version=4, as_frame=True, parser="auto")
X = mice.data.to_numpy(dtype=float)
y = mice.target.to_numpy()

clf = make_pipeline(
    KNNImputer(n_neighbors=5),
    TSPClassifier(
        n_pairs="auto",
        max_pairs=9,
        cv=5,
        exact_pairs=True,
        multiclass="ovo",
    ),
)

outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print(cross_val_score(clf, X, y, cv=outer_cv).mean())
```

For this README example, `max_pairs=9` was selected by an exploratory sweep of
odd ceilings on the same fixed 5-fold split. Use nested cross-validation or a
held-out test set if you need an unbiased final estimate.

```python
sweep_scores = {}

for max_pairs in range(1, 16, 2):
    sweep_clf = make_pipeline(
        KNNImputer(n_neighbors=5),
        TSPClassifier(
            n_pairs="auto",
            max_pairs=max_pairs,
            cv=5,
            exact_pairs=True,
            multiclass="ovo",
        ),
    )
    score = cross_val_score(sweep_clf, X, y, cv=outer_cv).mean()
    sweep_scores[max_pairs] = score

best_max_pairs = max(sweep_scores, key=sweep_scores.get)
print(best_max_pairs, f"{sweep_scores[best_max_pairs]:.4f}")
```

The baseline rows use the same imputer and outer split:

```python
baseline_models = {
    "Logistic regression": make_pipeline(
        KNNImputer(n_neighbors=5),
        StandardScaler(),
        LogisticRegression(max_iter=5000),
    ),
    "RBF SVC": make_pipeline(
        KNNImputer(n_neighbors=5),
        StandardScaler(),
        SVC(kernel="rbf"),
    ),
    "Random forest": make_pipeline(
        KNNImputer(n_neighbors=5),
        RandomForestClassifier(random_state=42),
    ),
    "Extra trees": make_pipeline(
        KNNImputer(n_neighbors=5),
        ExtraTreesClassifier(random_state=42),
    ),
}

for name, model in baseline_models.items():
    score = cross_val_score(model, X, y, cv=outer_cv).mean()
    print(name, f"{score:.4f}")
```

This exploratory fixed-split run gave:

| Model | Mean accuracy |
| --- | ---: |
| `TSPClassifier`, one-vs-one | 0.7935 |
| Logistic regression | 0.9898 |
| RBF SVC | 0.9972 |
| Random forest | 0.9944 |
| Extra trees | 0.9991 |

Inspect the learned one-vs-one protein-pair rules after fitting the pipeline on
the full dataset:

```python
clf.fit(X, y)

tsp = clf.named_steps["tspclassifier"]
feature_names = mice.data.columns

for (negative_class, positive_class), model in zip(tsp.tasks_, tsp.estimators_):
    print(f"\n{negative_class} vs {positive_class}")
    print(f"selected k = {model.k}")

    for rank, ((i, j), direction, delta, gamma) in enumerate(
        zip(model.pairs, model.directions, model.delta, model.gamma),
        start=1,
    ):
        protein_i = feature_names[int(i)]
        protein_j = feature_names[int(j)]
        operator = "<" if direction == 1 else ">"

        print(
            f"{rank:2d}. {protein_i} {operator} {protein_j} "
            f"votes for {positive_class}; "
            f"delta={delta:.3f}, gamma={gamma:.3f}"
        )
```

On this dataset, flexible baselines classify the experimental groups almost
perfectly. TSP is lower-accuracy but returns transparent protein-pair ordering
rules instead of opaque multifeature decision boundaries.

## References

- Shi, P., Ray, S., Zhu, Q., & Kon, M. A. (2011). Top scoring pairs for feature selection in machine learning and applications to cancer outcome prediction. *BMC Bioinformatics, 12*, Article 375. doi:10.1186/1471-2105-12-375.
- Tan, A. C., Naiman, D. Q., Xu, L., Winslow, R. L., & Geman, D. (2005). Simple decision rules for classifying human cancers from gene expression profiles. *Bioinformatics, 21*(20), 3896–3904. doi:10.1093/bioinformatics/bti631.
- Bari, M. G., Salekin, S., & Zhang, J. M. (2017). A robust and efficient feature selection algorithm for microarray data. *Molecular Informatics, 36*(4), Article 1600099. doi:10.1002/minf.201600099.
- Lin, X., Huang, X., Zhou, L., Ren, W., Zeng, J., Yao, W., & Wang, X. (2019). The robust classification model based on combinatorial features. *IEEE/ACM Transactions on Computational Biology and Bioinformatics, 16*(2), 650–657. doi:10.1109/TCBB.2017.2779512.
- Wu, C., Xie, X., Yang, X., Du, M., Lin, H., & Huang, J. (2025). Applications of gene pair methods in clinical research: Advancing precision medicine. *Molecular Biomedicine, 6*(1), Article 22. doi:10.1186/s43556-025-00263-w.

## License

MIT License.
