import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import doubleml as dml
from doubleml.irm.datasets import make_ssm_data


@pytest.fixture(scope="module", params=["missing-at-random", "nonignorable"])
def score(request):
    return request.param


@pytest.fixture(scope="module")
def dml_ssm_fixture(score):
    np.random.seed(3141)
    dml_data = make_ssm_data(n_obs=500, dim_x=5, mar=(score == "missing-at-random"))
    dml_ssm = dml.DoubleMLSSM(
        dml_data, LinearRegression(), LogisticRegression(), LogisticRegression(), n_folds=3, n_rep=2, score=score
    )
    dml_ssm.fit()

    return {"dml_ssm": dml_ssm, "y": dml_data.y, "d": dml_data.d, "s": dml_data.s}


@pytest.mark.ci
def test_ssm_outcome_targets_selected_arm_only(dml_ssm_fixture):
    # ml_g_d0 / ml_g_d1 estimate E[Y|D=d,S=1,X]: only the selected observations of the arm (y observed) have a target
    dml_ssm, y, d, s = (dml_ssm_fixture[key] for key in ["dml_ssm", "y", "d", "s"])
    for learner, d_value in [("ml_g_d0", 0), ("ml_g_d1", 1)]:
        cond_sample = (d == d_value) & (s == 1)
        for i_rep in range(dml_ssm.n_rep):
            targets = dml_ssm.nuisance_targets[learner][:, i_rep, 0]
            assert np.all(np.isnan(targets[~cond_sample]))
            np.testing.assert_array_equal(targets[cond_sample], y[cond_sample])


@pytest.mark.ci
def test_ssm_propensity_targets_all_obs(dml_ssm_fixture):
    dml_ssm, d, s = (dml_ssm_fixture[key] for key in ["dml_ssm", "d", "s"])
    for i_rep in range(dml_ssm.n_rep):
        np.testing.assert_array_equal(dml_ssm.nuisance_targets["ml_pi"][:, i_rep, 0], s)
        np.testing.assert_array_equal(dml_ssm.nuisance_targets["ml_m"][:, i_rep, 0], d)


@pytest.mark.ci
def test_ssm_outcome_loss_selected_arm_only(dml_ssm_fixture):
    dml_ssm, y, d, s = (dml_ssm_fixture[key] for key in ["dml_ssm", "y", "d", "s"])
    eval_res = dml_ssm.evaluate_learners()
    for learner, d_value in [("ml_g_d0", 0), ("ml_g_d1", 1)]:
        cond_sample = (d == d_value) & (s == 1)
        for i_rep in range(dml_ssm.n_rep):
            preds = dml_ssm.predictions[learner][:, i_rep, 0]
            rmse_cond_sample = np.sqrt(np.mean(np.square(y[cond_sample] - preds[cond_sample])))
            assert np.isclose(dml_ssm.nuisance_loss[learner][i_rep, 0], rmse_cond_sample, rtol=1e-12, atol=0)
            assert np.isclose(eval_res[learner][i_rep, 0], rmse_cond_sample, rtol=1e-12, atol=0)
