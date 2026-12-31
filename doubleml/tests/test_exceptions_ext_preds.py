import re

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression

from doubleml import DoubleMLCVAR, DoubleMLData, DoubleMLIRM, DoubleMLLPQ, DoubleMLQTE
from doubleml.irm.datasets import make_iivm_data, make_irm_data
from doubleml.utils import DMLDummyClassifier, DMLDummyRegressor

df_irm = make_irm_data(n_obs=10, dim_x=2, theta=0.5, return_type="DataFrame")
ext_predictions = {"d": {}}


@pytest.mark.ci
def test_cvar_external_prediction_exception():
    msg = "External predictions not implemented for DoubleMLCVAR."
    with pytest.raises(NotImplementedError, match=msg):
        cvar = DoubleMLCVAR(DoubleMLData(df_irm, "y", "d"), DMLDummyRegressor(), DMLDummyClassifier(), treatment=1)
        cvar.fit(external_predictions=ext_predictions)


@pytest.mark.ci
def test_qte_external_prediction_exception():
    msg = "External predictions not implemented for DoubleMLQTE."
    with pytest.raises(NotImplementedError, match=msg):
        qte = DoubleMLQTE(DoubleMLData(df_irm, "y", "d"), DMLDummyClassifier(), DMLDummyClassifier())
        qte.fit(external_predictions=ext_predictions)


@pytest.mark.ci
@pytest.mark.parametrize(
    "ext_learners",
    [["ml_m_z"], ["ml_g_du_z0", "ml_g_du_z1"], ["ml_m_z", "ml_g_du_z0", "ml_g_du_z1", "ml_m_d_z0"]],
)
def test_lpq_partial_external_predictions_exception(ext_learners):
    np.random.seed(3141)
    df_iivm = make_iivm_data(n_obs=500, dim_x=5, theta=0.5, alpha_x=1.0, return_type="DataFrame")
    dml_data = DoubleMLData(df_iivm, "y", "d", z_cols="z")
    lpq = DoubleMLLPQ(dml_data, LogisticRegression(), LogisticRegression(), treatment=1)
    partial_ext_predictions = {"d": {learner: np.full((dml_data.n_obs, 1), 0.5) for learner in ext_learners}}

    provided = [learner for learner in lpq.params_names if learner in ext_learners]
    missing = [learner for learner in lpq.params_names if learner not in ext_learners]
    msg = re.escape(
        "External predictions for all estimations or for none are required. "
        f"Got external predictions for {provided}, but not for {missing}."
    )
    with pytest.raises(ValueError, match=msg):
        lpq.fit(external_predictions=partial_ext_predictions)


@pytest.mark.ci
def test_sensitivity_benchmark_external_prediction_exception():
    msg = "fit_args must be a dict. "
    with pytest.raises(TypeError, match=msg):
        fit_args = []
        irm = DoubleMLIRM(DoubleMLData(df_irm, "y", "d"), RandomForestRegressor(), RandomForestClassifier())
        irm.fit()
        irm.sensitivity_analysis()
        irm.sensitivity_benchmark(benchmarking_set=["X1"], fit_args=fit_args)
