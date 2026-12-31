"""Tests for learner validation and prediction in doubleml.utils._learner."""

import warnings

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from doubleml.utils._learner import LearnerSpec, predict_nuisance


@pytest.mark.ci
def test_learner_spec_requires_regressor_or_classifier():
    """LearnerSpec must have at least one of allow_regressor / allow_classifier set to True."""
    msg = r"LearnerSpec 'ml_x': at least one of allow_regressor or allow_classifier must be True\."
    with pytest.raises(ValueError, match=msg):
        LearnerSpec("ml_x", allow_regressor=False, allow_classifier=False)


@pytest.mark.ci
@pytest.mark.parametrize("label", [0, 1])
def test_predict_nuisance_single_class(label, recwarn):
    X = np.arange(3).reshape(-1, 1)
    learner = DummyClassifier().fit(X, np.full(3, label))

    predictions = predict_nuisance(learner, X, is_classifier=True)

    assert "fitted on a single class" in str(recwarn.pop(UserWarning).message)
    np.testing.assert_array_equal(predictions, np.full(3, float(label)))
    assert predictions.dtype == np.dtype(float)


@pytest.mark.ci
def test_predict_nuisance_two_classes():
    X = np.arange(3).reshape(-1, 1)
    learner = DummyClassifier().fit(X, [0, 0, 1])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predictions = predict_nuisance(learner, X, is_classifier=True)

    np.testing.assert_array_equal(predictions, learner.predict_proba(X)[:, 1])
