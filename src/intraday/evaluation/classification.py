"""E2: fit high-volatility thresholds and classifier inside each train fold."""
def fit_high_volatility_classifier(X_train, rv_train, *, inner_folds, quantile=0.9):
    """Return estimator + per-asset/H train-only threshold metadata."""
    raise NotImplementedError("E2: define threshold, PR-AUC convention and calibration")
