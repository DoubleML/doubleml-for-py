import numpy as np
import pytest
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import doubleml as dml
import doubleml.plm.plr as plr_module
from doubleml.irm.datasets import make_irm_data
from doubleml.plm.datasets import make_lplr_LZZ2020, make_plr_CCDDHNR2018
from doubleml.tests._utils_tune_optuna import (
    _SAMPLER_CASES,
    _assert_tree_params,
    _basic_optuna_settings,
    _small_tree_params,
)


@pytest.fixture(scope="module", params=["partialling out", "IV-type"])
def score(request):
    return request.param


@pytest.mark.ci
@pytest.mark.parametrize("sampler_name,optuna_sampler", _SAMPLER_CASES, ids=[case[0] for case in _SAMPLER_CASES])
def test_doubleml_plr_optuna_tune(sampler_name, optuna_sampler, score):
    np.random.seed(3141)
    alpha = 0.5
    dml_data = make_plr_CCDDHNR2018(n_obs=500, dim_x=5, alpha=alpha)

    ml_l = DecisionTreeRegressor(random_state=123)
    ml_m = DecisionTreeRegressor(random_state=456)
    ml_g = DecisionTreeRegressor(random_state=789) if score == "IV-type" else None

    dml_plr = dml.DoubleMLPLR(dml_data, ml_l, ml_m, ml_g=ml_g, n_folds=2, score=score)
    dml_plr.fit()
    untuned_score = dml_plr.evaluate_learners()

    optuna_params = {"ml_l": _small_tree_params, "ml_m": _small_tree_params}
    if score == "IV-type":
        optuna_params["ml_g"] = _small_tree_params

    tune_res = dml_plr.tune_ml_models(
        ml_param_space=optuna_params,
        optuna_settings=_basic_optuna_settings({"sampler": optuna_sampler}),
        return_tune_res=True,
    )

    dml_plr.fit()
    tuned_score = dml_plr.evaluate_learners()

    best_param_dict = {
        "ml_l": tune_res[0]["ml_l"].best_params,
        "ml_m": tune_res[0]["ml_m"].best_params,
    }
    if score == "IV-type":
        best_param_dict["ml_g"] = tune_res[0]["ml_g"].best_params

    assert isinstance(tune_res[0], dict)
    assert set(tune_res[0].keys()) == best_param_dict.keys()

    for params_name, params in best_param_dict.items():
        _assert_tree_params(params)

        assert hasattr(tune_res[0][params_name], "best_params")
        assert tune_res[0][params_name].best_params["max_depth"] == params["max_depth"]

    # ensure tuning improved RMSE
    assert tuned_score["ml_l"] < untuned_score["ml_l"]
    assert tuned_score["ml_m"] < untuned_score["ml_m"]
    if score == "IV-type":
        assert tuned_score["ml_g"] < untuned_score["ml_g"]


def _plr_partialling_out_score(y, d, l_hat, m_hat, g_hat, smpls):
    u_hat = y - l_hat
    v_hat = d - m_hat
    return -v_hat * v_hat, v_hat * u_hat


@pytest.mark.ci
@pytest.mark.parametrize("score", ["IV-type", "callable"])
def test_doubleml_plr_optuna_tune_classifier_ml_g_target(monkeypatch, score):
    # the initial theta for the ml_g target uses the predicted probabilities of class 1 of classifiers
    np.random.seed(3141)
    if score == "IV-type":
        # binary treatment
        dml_data = make_irm_data(n_obs=500, dim_x=5)
        ml_l = DecisionTreeRegressor(random_state=123)
    else:
        # binary outcome and treatment; a classifier ml_l is only possible with a callable score
        dml_data = make_lplr_LZZ2020(n_obs=500, dim_x=20, treatment="binary")
        ml_l = DecisionTreeClassifier(random_state=123)
        score = _plr_partialling_out_score
    ml_m = DecisionTreeClassifier(random_state=456)
    ml_g = DecisionTreeRegressor(random_state=789)
    dml_plr = dml.DoubleMLPLR(dml_data, ml_l, ml_m, ml_g=ml_g, n_folds=2, score=score)

    targets = {}
    tune_optuna = plr_module._dml_tune_optuna

    def tune_optuna_spy(y, *args, **kwargs):
        targets[kwargs["learner_name"]] = np.copy(y)
        return tune_optuna(y, *args, **kwargs)

    monkeypatch.setattr(plr_module, "_dml_tune_optuna", tune_optuna_spy)

    cv = KFold(n_splits=3, shuffle=True, random_state=42)
    optuna_params = {"ml_l": _small_tree_params, "ml_m": _small_tree_params, "ml_g": _small_tree_params}
    tune_res = dml_plr.tune_ml_models(
        ml_param_space=optuna_params,
        cv=cv,
        optuna_settings=_basic_optuna_settings(),
        return_tune_res=True,
    )

    x, y, d = dml_data.x, dml_data.y, dml_data.d
    l_method = "predict_proba" if isinstance(ml_l, DecisionTreeClassifier) else "predict"
    l_hat = cross_val_predict(tune_res[0]["ml_l"].best_estimator, x, y, cv=cv, method=l_method)
    if l_method == "predict_proba":
        l_hat = l_hat[:, 1]
    m_hat = cross_val_predict(tune_res[0]["ml_m"].best_estimator, x, d, cv=cv, method="predict_proba")[:, 1]
    theta_initial = np.mean((d - m_hat) * (y - l_hat)) / np.mean((d - m_hat) ** 2)
    np.testing.assert_allclose(targets["ml_g"], y - theta_initial * d)
    _assert_tree_params(tune_res[0]["ml_g"].best_params)
