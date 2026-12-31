import math

import numpy as np
import pytest
from sklearn.linear_model import ElasticNet, Lasso, LogisticRegression

import doubleml as dml
import doubleml.plm.plr as plr_module
from doubleml.irm.datasets import make_irm_data
from doubleml.plm.datasets import make_lplr_LZZ2020

from ...tests._utils import _clone, draw_smpls
from ._utils_plr_manual import boot_plr, fit_plr, tune_nuisance_plr


@pytest.fixture(scope="module", params=[Lasso(), ElasticNet()])
def learner_l(request):
    return request.param


@pytest.fixture(scope="module", params=[Lasso(), ElasticNet()])
def learner_m(request):
    return request.param


@pytest.fixture(scope="module", params=[Lasso(), ElasticNet()])
def learner_g(request):
    return request.param


@pytest.fixture(scope="module", params=["partialling out", "IV-type"])
def score(request):
    return request.param


@pytest.fixture(scope="module", params=[True, False])
def tune_on_folds(request):
    return request.param


def get_par_grid(learner):
    if learner.__class__ == Lasso:
        par_grid = {"alpha": np.linspace(0.05, 0.95, 7)}
    else:
        assert learner.__class__ == ElasticNet
        par_grid = {"l1_ratio": [0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1], "alpha": np.linspace(0.05, 1.0, 7)}
    return par_grid


@pytest.fixture(scope="module")
def dml_plr_fixture(generate_data2, learner_l, learner_m, learner_g, score, tune_on_folds):
    par_grid = {"ml_l": get_par_grid(learner_l), "ml_m": get_par_grid(learner_m), "ml_g": get_par_grid(learner_g)}
    n_folds_tune = 4

    boot_methods = ["normal"]
    n_folds = 2
    n_rep_boot = 502

    # collect data
    obj_dml_data = generate_data2

    # Set machine learning methods for m & g
    ml_l = _clone(learner_l)
    ml_m = _clone(learner_m)
    if score == "IV-type":
        ml_g = _clone(learner_g)
    else:
        ml_g = None

    np.random.seed(3141)
    dml_plr_obj = dml.DoubleMLPLR(obj_dml_data, ml_l, ml_m, ml_g, n_folds, score=score)

    # tune hyperparameters
    tune_res = dml_plr_obj.tune(par_grid, tune_on_folds=tune_on_folds, n_folds_tune=n_folds_tune, return_tune_res=True)
    assert isinstance(tune_res, list)

    # fit with tuned parameters
    dml_plr_obj.fit()

    np.random.seed(3141)
    y = obj_dml_data.y
    x = obj_dml_data.x
    d = obj_dml_data.d
    n_obs = len(y)
    all_smpls = draw_smpls(n_obs, n_folds)
    smpls = all_smpls[0]

    tune_g = score == "IV-type"
    if tune_on_folds:
        l_params, m_params, g_params = tune_nuisance_plr(
            y,
            x,
            d,
            _clone(learner_l),
            _clone(learner_m),
            _clone(learner_g),
            smpls,
            n_folds_tune,
            par_grid["ml_l"],
            par_grid["ml_m"],
            par_grid["ml_g"],
            tune_g,
        )
    else:
        xx = [(np.arange(len(y)), np.array([]))]
        l_params, m_params, g_params = tune_nuisance_plr(
            y,
            x,
            d,
            _clone(learner_l),
            _clone(learner_m),
            _clone(learner_g),
            xx,
            n_folds_tune,
            par_grid["ml_l"],
            par_grid["ml_m"],
            par_grid["ml_g"],
            tune_g,
        )
        l_params = l_params * n_folds
        g_params = g_params * n_folds
        m_params = m_params * n_folds

    res_manual = fit_plr(
        y,
        x,
        d,
        _clone(learner_l),
        _clone(learner_m),
        _clone(learner_g),
        all_smpls,
        score,
        l_params=l_params,
        m_params=m_params,
        g_params=g_params,
    )

    res_dict = {
        "coef": dml_plr_obj.coef.item(),
        "coef_manual": res_manual["theta"],
        "se": dml_plr_obj.se.item(),
        "se_manual": res_manual["se"],
        "boot_methods": boot_methods,
    }

    for bootstrap in boot_methods:
        np.random.seed(3141)
        boot_t_stat = boot_plr(
            y,
            d,
            res_manual["thetas"],
            res_manual["ses"],
            res_manual["all_l_hat"],
            res_manual["all_m_hat"],
            res_manual["all_g_hat"],
            all_smpls,
            score,
            bootstrap,
            n_rep_boot,
        )

        np.random.seed(3141)
        dml_plr_obj.bootstrap(method=bootstrap, n_rep_boot=n_rep_boot)
        res_dict["boot_t_stat" + bootstrap] = dml_plr_obj.boot_t_stat
        res_dict["boot_t_stat" + bootstrap + "_manual"] = boot_t_stat.reshape(-1, 1, 1)

    return res_dict


@pytest.mark.ci
def test_dml_plr_coef(dml_plr_fixture):
    assert math.isclose(dml_plr_fixture["coef"], dml_plr_fixture["coef_manual"], rel_tol=1e-9, abs_tol=1e-4)


@pytest.mark.ci
def test_dml_plr_se(dml_plr_fixture):
    assert math.isclose(dml_plr_fixture["se"], dml_plr_fixture["se_manual"], rel_tol=1e-9, abs_tol=1e-4)


@pytest.mark.ci
def test_dml_plr_boot(dml_plr_fixture):
    for bootstrap in dml_plr_fixture["boot_methods"]:
        assert np.allclose(
            dml_plr_fixture["boot_t_stat" + bootstrap],
            dml_plr_fixture["boot_t_stat" + bootstrap + "_manual"],
            rtol=1e-9,
            atol=1e-4,
        )


def _plr_partialling_out_score(y, d, l_hat, m_hat, g_hat, smpls):
    u_hat = y - l_hat
    v_hat = d - m_hat
    return -v_hat * v_hat, v_hat * u_hat


@pytest.mark.ci
@pytest.mark.parametrize("score", ["IV-type", "callable"])
def test_dml_plr_tune_classifier_ml_g_target(monkeypatch, score):
    # the initial theta for the ml_g target uses the predicted probabilities of class 1 of classifiers, not class labels
    np.random.seed(3141)
    if score == "IV-type":
        # binary treatment
        dml_data = make_irm_data(n_obs=500, dim_x=5)
        ml_l, par_grid_l = Lasso(), {"alpha": [0.05, 0.1]}
    else:
        # binary outcome and treatment; a classifier ml_l is only possible with a callable score
        dml_data = make_lplr_LZZ2020(n_obs=500, dim_x=20, treatment="binary")
        ml_l, par_grid_l = LogisticRegression(), {"C": [0.5, 1.0]}
        score = _plr_partialling_out_score
    ml_m = LogisticRegression()
    ml_g = Lasso()
    dml_plr = dml.DoubleMLPLR(dml_data, ml_l, ml_m, ml_g, n_folds=2, score=score)

    targets = []
    tune = plr_module._dml_tune

    def tune_spy(y, x, train_inds, learner, *args, **kwargs):
        if learner is ml_g:
            targets.append(np.copy(y))
        return tune(y, x, train_inds, learner, *args, **kwargs)

    monkeypatch.setattr(plr_module, "_dml_tune", tune_spy)

    param_grids = {"ml_l": par_grid_l, "ml_m": {"C": [0.5, 1.0]}, "ml_g": {"alpha": [0.05, 0.1]}}
    tune_res = dml_plr.tune(param_grids, return_tune_res=True)

    # without tune_on_folds, the learners are tuned on all observations
    x, y, d = dml_data.x, dml_data.y, dml_data.d
    l_tune, m_tune = tune_res[0]["tune_res"]["l_tune"][0], tune_res[0]["tune_res"]["m_tune"][0]
    l_hat = l_tune.predict_proba(x)[:, 1] if isinstance(ml_l, LogisticRegression) else l_tune.predict(x)
    m_hat = m_tune.predict_proba(x)[:, 1]
    theta_initial = np.mean((d - m_hat) * (y - l_hat)) / np.mean((d - m_hat) ** 2)
    assert len(targets) == 1
    np.testing.assert_allclose(targets[0], y - theta_initial * d)
