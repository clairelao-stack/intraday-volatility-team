"""C: Ridge/Lasso, train-only Pipeline transforms and inner time-fold search."""
def fit_linear(X_train, y_train, *, method, inner_folds, seed=4500):
    """Return a fitted estimator. No outer validation/test fitting allowed."""
    raise NotImplementedError("C3: implement ridge/lasso with inner time-fold tuning")
