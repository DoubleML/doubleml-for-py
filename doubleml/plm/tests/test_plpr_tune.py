import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import Lasso, LogisticRegression

import doubleml as dml
import doubleml.plm.plpr as plpr_module

from ..datasets import make_plpr_CP2025


@pytest.fixture(scope="module", params=[Lasso()])
def learner_l(request):
    return request.param


@pytest.fixture(scope="module", params=[Lasso()])
def learner_m(request):
    return request.param


@pytest.fixture(scope="module", params=[Lasso()])
def learner_g(request):
    return request.param


@pytest.fixture(scope="module", params=["partialling out", "IV-type"])
def score(request):
    return request.param


@pytest.fixture(scope="module", params=["cre_general", "cre_normal", "fd_exact", "wg_approx"])
def approach(request):
    return request.param


def get_par_grid():
    par_grid = {"alpha": np.linspace(0.05, 0.95, 7)}
    return par_grid


@pytest.fixture(scope="module")
def dml_plpr_fixture(
    learner_l,
    learner_m,
    learner_g,
    score,
    approach,
    tune_on_folds=False,
):
    par_grid = {
        "ml_l": get_par_grid(),
        "ml_m": get_par_grid(),
        "ml_g": get_par_grid(),
    }
    n_folds_tune = 4
    n_folds = 5
    theta = 0.5

    ml_l = clone(learner_l)
    ml_m = clone(learner_m)
    ml_g = clone(learner_g)

    np.random.seed(3141)
    plpr_data = make_plpr_CP2025(theta=theta)
    obj_dml_data = dml.DoubleMLPanelData(
        plpr_data,
        y_col="y",
        d_cols="d",
        t_col="time",
        id_col="id",
        static_panel=True,
    )
    dml_sel_obj = dml.DoubleMLPLPR(
        obj_dml_data,
        ml_l,
        ml_m,
        ml_g,
        n_folds=n_folds,
        score=score,
        approach=approach,
    )

    # tune hyperparameters
    tune_res = dml_sel_obj.tune(par_grid, tune_on_folds=tune_on_folds, n_folds_tune=n_folds_tune, return_tune_res=False)
    assert isinstance(tune_res, dml.DoubleMLPLPR)

    dml_sel_obj.fit()

    res_dict = {
        "coef": dml_sel_obj.coef[0],
        "se": dml_sel_obj.se[0],
        "true_coef": theta,
    }

    return res_dict


@pytest.mark.ci
def test_dml_plpr_coef(dml_plpr_fixture):
    # true_coef should lie within three standard deviations of the estimate
    coef = dml_plpr_fixture["coef"]
    se = dml_plpr_fixture["se"]
    true_coef = dml_plpr_fixture["true_coef"]
    assert abs(coef - true_coef) <= 3.0 * se


@pytest.mark.ci
@pytest.mark.parametrize("cre_approach", ["cre_general", "cre_normal"])
def test_dml_plpr_tune_classifier_ml_g_target(monkeypatch, cre_approach):
    # the initial theta for the ml_g target uses the predicted probabilities of class 1 of a classifier ml_m, not class labels
    np.random.seed(3141)
    df = make_plpr_CP2025(theta=0.5, dim_x=5)
    # binary treatment; a classifier ml_m is only possible with the approaches cre_general and cre_normal
    df["d"] = (df["d"] > df["d"].median()).astype(float)
    dml_data = dml.DoubleMLPanelData(df, y_col="y", d_cols="d", t_col="time", id_col="id", static_panel=True)

    ml_l, ml_m, ml_g = Lasso(), LogisticRegression(), Lasso()
    dml_obj = dml.DoubleMLPLPR(dml_data, ml_l, ml_m, ml_g, n_folds=2, score="IV-type", approach=cre_approach)

    targets = []
    tune = plpr_module._dml_tune

    def tune_spy(y, x, train_inds, learner, *args, **kwargs):
        if learner is ml_g:
            targets.append(np.copy(y))
        return tune(y, x, train_inds, learner, *args, **kwargs)

    monkeypatch.setattr(plpr_module, "_dml_tune", tune_spy)

    param_grids = {"ml_l": {"alpha": [0.05, 0.1]}, "ml_m": {"C": [0.5, 1.0]}, "ml_g": {"alpha": [0.05, 0.1]}}
    tune_res = dml_obj.tune(param_grids, return_tune_res=True)

    # without tune_on_folds, the learners are tuned on all observations
    x, y, d = dml_obj.data_transform.x, dml_obj.data_transform.y, dml_obj.data_transform.d
    x_m = np.column_stack((x, dml_obj.d_mean[:, 0])) if cre_approach == "cre_normal" else x
    l_hat = tune_res[0]["tune_res"]["l_tune"][0].predict(x)
    m_hat = tune_res[0]["tune_res"]["m_tune"][0].predict_proba(x_m)[:, 1]
    theta_initial = np.mean((d - m_hat) * (y - l_hat)) / np.mean((d - m_hat) ** 2)
    assert len(targets) == 1
    np.testing.assert_allclose(targets[0], y - theta_initial * d)
