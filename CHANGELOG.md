# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Regression tests for OvO score-based prediction, auto-`k` screening, NumPy
  scalar parameters, strict parameter validation, and the README quick start.
- A scikit-learn estimator contract test with documented exceptions for the
  generic accuracy threshold and intentional `int8` transformer output.
- GitHub Actions CI for Python 3.10–3.13, formatting, linting, strict typing,
  distribution builds, and an installed-wheel smoke test.
- Ruff and the build frontend in the development dependencies.

### Changed

- Auto-`k` final fits now retain the same candidate features used by their
  max-`k` CV folds, rather than re-screening with the selected `k`.
- OvO `decision_function()` now returns the combined vote-and-margin scores used
  by `predict()` instead of margins alone.
- Pinned Ruff and mypy for reproducible quality checks and removed obsolete
  Numba decorator type suppressions.
- Reformatted and expanded the test suite.

### Fixed

- OvO class predictions now always agree with the highest decision-function
  score.
- Reject Boolean, non-integral, and non-Boolean parameter values consistently
  with `TSPTypeError` / `TSPValueError`.
- Scikit-learn compatibility error messages for single-class, single-feature,
  and prediction-time feature-count validation.
- Exclude the local handoff file from source distributions.

## [0.1.0] - 2026-06-17

### Added

- Installable `tspfs` package using a `src` layout, PEP 621 metadata, and
  Hatchling.
- PEP 561 `py.typed` marker and a strict mypy configuration with narrow,
  documented relaxations at NumPy and scikit-learn boundaries.
- Typed `TSPError`, `TSPValueError`, and `TSPTypeError` exceptions that retain
  compatibility with built-in exception handlers.
- Golden-value regression tests for binary and multiclass prediction, decision
  functions, and vote transformations.
- API, algorithm, persistence, validation, and real-data example documentation.
- MIT license.

### Changed

- Migrated the research implementation from Poetry and a flat package layout to
  standardized, build-backend-independent packaging.
- Renamed the internal estimator module to `estimator.py` while preserving
  `from tspfs import TSPClassifier`.
- Consolidated duplicated OvO vote and margin accumulation in one helper.
- Improved fitted-attribute annotations and public docstrings.

### Removed

- The unused direct SciPy dependency.
- Unused per-pair probability state and associated hot-loop calculations.

### Fixed

- Pointed package repository metadata to `odinokov/tsp-classifier`.
- Preserved pre-port numerical behavior through golden-value regression tests.

[Unreleased]: https://github.com/odinokov/tsp-classifier/compare/0a70c4a...HEAD
[0.1.0]: https://github.com/odinokov/tsp-classifier/tree/0a70c4a
