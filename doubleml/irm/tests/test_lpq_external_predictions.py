import math

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

from doubleml import DoubleMLData, DoubleMLLPQ
from doubleml.irm.datasets import make_iivm_data
from doubleml.utils import DMLDummyClassifier

from ...tests._utils import draw_smpls


@pytest.fixture(scope="module", params=[1, 3])
def n_rep(request):
    return request.param


@pytest.fixture(scope="module", params=[True, False])
def normalize_ipw(request):
    return request.param


@pytest.fixture(scope="module")
def doubleml_lpq_fixture(n_rep, normalize_ipw):
    ext_predictions = {"d": {}}
    np.random.seed(3141)
    data = make_iivm_data(theta=0.5, n_obs=2000, dim_x=10, alpha_x=1.0, return_type="DataFrame")

    dml_data = DoubleMLData(data, "y", "d", z_cols="z")
    all_smpls = draw_smpls(len(dml_data.y), 5, n_rep=n_rep, groups=dml_data.d)

    kwargs = {
        "obj_dml_data": dml_data,
        "score": "LPQ",
        "n_rep": n_rep,
        "normalize_ipw": normalize_ipw,
        "draw_sample_splitting": False,
    }

    ml_g = LogisticRegression()
    ml_m = LogisticRegression()

    dml_lpq = DoubleMLLPQ(ml_g=ml_g, ml_m=ml_m, **kwargs)
    dml_lpq.set_sample_splitting(all_smpls)

    np.random.seed(3141)
    dml_lpq.fit(store_predictions=True)

    ext_predictions["d"]["ml_m_z"] = dml_lpq.predictions["ml_m_z"][:, :, 0]
    ext_predictions["d"]["ml_m_d_z0"] = dml_lpq.predictions["ml_m_d_z0"][:, :, 0]
    ext_predictions["d"]["ml_m_d_z1"] = dml_lpq.predictions["ml_m_d_z1"][:, :, 0]
    ext_predictions["d"]["ml_g_du_z0"] = dml_lpq.predictions["ml_g_du_z0"][:, :, 0]
    ext_predictions["d"]["ml_g_du_z1"] = dml_lpq.predictions["ml_g_du_z1"][:, :, 0]

    dml_lpq_ext = DoubleMLLPQ(ml_g=DMLDummyClassifier(), ml_m=DMLDummyClassifier(), **kwargs)
    dml_lpq_ext.set_sample_splitting(all_smpls)

    np.random.seed(3141)
    dml_lpq_ext.fit(external_predictions=ext_predictions)

    res_dict = {"coef_normal": dml_lpq.coef.item(), "coef_ext": dml_lpq_ext.coef.item()}

    return res_dict


@pytest.mark.ci
@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")
def test_doubleml_lpq_coef(doubleml_lpq_fixture):
    assert math.isclose(doubleml_lpq_fixture["coef_normal"], doubleml_lpq_fixture["coef_ext"], rel_tol=1e-9, abs_tol=1e-4)


@pytest.mark.ci
@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")
def test_doubleml_lpq_external_predictions_store_models():
    """External predictions for all learners can be combined with store_models=True; no models are stored then."""
    np.random.seed(3141)
    n_folds, n_rep = 3, 2
    data = make_iivm_data(theta=0.5, n_obs=1000, dim_x=5, alpha_x=1.0, return_type="DataFrame")
    dml_data = DoubleMLData(data, "y", "d", z_cols="z")
    all_smpls = draw_smpls(dml_data.n_obs, n_folds, n_rep=n_rep, groups=dml_data.d)

    def fit_lpq(ml_g, ml_m, external_predictions=None, store_models=False):
        dml_lpq = DoubleMLLPQ(dml_data, ml_g=ml_g, ml_m=ml_m, n_folds=n_folds, n_rep=n_rep, draw_sample_splitting=False)
        dml_lpq.set_sample_splitting(all_smpls)
        return dml_lpq.fit(external_predictions=external_predictions, store_models=store_models)

    dml_lpq = fit_lpq(LogisticRegression(), LogisticRegression(), store_models=True)
    ext_predictions = {"d": {learner: dml_lpq.predictions[learner][:, :, 0] for learner in dml_lpq.params_names}}
    dml_lpq_ext = fit_lpq(DMLDummyClassifier(), DMLDummyClassifier(), ext_predictions)
    dml_lpq_ext_models = fit_lpq(DMLDummyClassifier(), DMLDummyClassifier(), ext_predictions, store_models=True)

    # storing the models doesn't change the estimate
    assert math.isclose(dml_lpq_ext_models.coef.item(), dml_lpq_ext.coef.item(), rel_tol=1e-12, abs_tol=1e-12)
    for learner in dml_lpq.params_names:
        for i_rep in range(n_rep):
            # internal fit: n_folds fitted models per repetition
            assert len(dml_lpq.models[learner]["d"][i_rep]) == n_folds
            for model in dml_lpq.models[learner]["d"][i_rep]:
                check_is_fitted(model)
            # external predictions for all learners: no models are fitted
            assert dml_lpq_ext_models.models[learner]["d"][i_rep] is None
