"""Extra Trees settings for the 148 inputs of Model 1."""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor


def features(z):
    # Same features and pre-survey information for all newly fitted estimators.
    return np.nan_to_num(z["features"], nan=-100)


def trees():
    return ExtraTreesRegressor(
        n_estimators=240, min_samples_leaf=5, max_features=0.65, n_jobs=4, random_state=161216
    )
