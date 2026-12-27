import math

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

import doubleml as dml
from doubleml.did.datasets import make_did_CS2021
from doubleml.did.utils._did_utils import _get_id_positions
from doubleml.utils import PSProcessorConfig


@pytest.fixture(
    scope="module",
    params=[
        [LinearRegression(), LogisticRegression(solver="lbfgs", max_iter=250)],
        [
            RandomForestRegressor(max_depth=5, n_estimators=10, random_state=42),
            RandomForestClassifier(max_depth=5, n_estimators=10, random_state=42),
        ],
    ],
)
def learner(request):
    return request.param


@pytest.fixture(scope="module", params=["observational", "experimental"])
def score(request):
    return request.param


@pytest.fixture(scope="module", params=[True, False])
def in_sample_normalization(request):
    return request.param


@pytest.fixture(scope="module", params=[0.1])
def clipping_threshold(request):
    return request.param


@pytest.fixture(scope="module", params=["datetime", "float"])
def time_type(request):
    return request.param


@pytest.fixture(scope="module")
def dml_did_binary_vs_did_fixture(time_type, learner, score, in_sample_normalization, clipping_threshold):
    n_obs = 500
    dpg = 1

    boot_methods = ["normal"]
    n_rep_boot = 50000

    # collect data
    df = make_did_CS2021(n_obs=n_obs, dgp_type=dpg, time_type=time_type)
    dml_panel_data = dml.data.DoubleMLPanelData(
        df, y_col="y", d_cols="d", id_col="id", t_col="t", x_cols=["Z1", "Z2", "Z3", "Z4"]
    )

    dml_args = {
        "ml_g": clone(learner[0]),
        "ml_m": clone(learner[1]),
        "n_folds": 3,
        "score": score,
        "in_sample_normalization": in_sample_normalization,
        "draw_sample_splitting": True,
    }

    dml_did_binary_obj = dml.did.DoubleMLDIDBinary(
        dml_panel_data,
        g_value=dml_panel_data.g_values[0],
        t_value_pre=dml_panel_data.t_values[0],
        t_value_eval=dml_panel_data.t_values[1],
        ps_processor_config=PSProcessorConfig(clipping_threshold=clipping_threshold),
        **dml_args,
    )
    dml_did_binary_obj.fit()

    df_wide = dml_did_binary_obj.data_subset.copy()
    dml_data = dml.data.DoubleMLDIDData(df_wide, y_col="y_diff", d_cols="G_indicator", x_cols=["Z1", "Z2", "Z3", "Z4"])
    dml_did_obj = dml.DoubleMLDID(
        dml_data,
        clipping_threshold=clipping_threshold,
        **dml_args,
    )

    # use external predictions (sample splitting is hard to synchronize)
    ext_predictions = {"G_indicator": {}}
    ext_predictions["G_indicator"]["ml_g0"] = _get_id_positions(
        dml_did_binary_obj.predictions["ml_g0"][:, :, 0], dml_did_binary_obj._id_positions
    )
    ext_predictions["G_indicator"]["ml_g1"] = _get_id_positions(
        dml_did_binary_obj.predictions["ml_g1"][:, :, 0], dml_did_binary_obj._id_positions
    )
    if score == "observational":
        ext_predictions["G_indicator"]["ml_m"] = _get_id_positions(
            dml_did_binary_obj.predictions["ml_m"][:, :, 0], dml_did_binary_obj._id_positions
        )
    dml_did_obj.fit(external_predictions=ext_predictions)

    res_dict = {
        "coef": dml_did_obj.coef,
        "coef_binary": dml_did_binary_obj.coef,
        "se": dml_did_obj.se,
        "se_binary": dml_did_binary_obj.se,
        "nuisance_loss": dml_did_obj.nuisance_loss,
        "nuisance_loss_binary": dml_did_binary_obj.nuisance_loss,
        "boot_methods": boot_methods,
        "dml_did_binary_obj": dml_did_binary_obj,
    }

    for bootstrap in boot_methods:
        np.random.seed(3141)
        dml_did_obj.bootstrap(method=bootstrap, n_rep_boot=n_rep_boot)
        np.random.seed(3141)
        dml_did_binary_obj.bootstrap(method=bootstrap, n_rep_boot=n_rep_boot)

        # approximately same ci (bootstrap not identical due to size of score)
        res_dict["boot_ci" + bootstrap] = dml_did_obj.confint(joint=True)
        res_dict["boot_ci" + bootstrap + "_binary"] = dml_did_binary_obj.confint(joint=True)

    # sensitivity tests
    res_dict["sensitivity_elements"] = dml_did_obj.sensitivity_elements
    res_dict["sensitivity_elements_binary"] = dml_did_binary_obj.sensitivity_elements

    dml_did_obj.sensitivity_analysis()
    dml_did_binary_obj.sensitivity_analysis()

    res_dict["sensitivity_params"] = dml_did_obj.sensitivity_params
    res_dict["sensitivity_params_binary"] = dml_did_binary_obj.sensitivity_params

    return res_dict


@pytest.mark.ci
def test_coefs(dml_did_binary_vs_did_fixture):
    assert math.isclose(
        dml_did_binary_vs_did_fixture["coef_binary"][0], dml_did_binary_vs_did_fixture["coef"][0], rel_tol=1e-9, abs_tol=1e-4
    )


@pytest.mark.ci
def test_ses(dml_did_binary_vs_did_fixture):
    assert math.isclose(
        dml_did_binary_vs_did_fixture["se_binary"][0], dml_did_binary_vs_did_fixture["se"][0], rel_tol=1e-9, abs_tol=1e-4
    )


@pytest.mark.ci
def test_boot(dml_did_binary_vs_did_fixture):
    for bootstrap in dml_did_binary_vs_did_fixture["boot_methods"]:
        assert np.allclose(
            dml_did_binary_vs_did_fixture["boot_ci" + bootstrap].values,
            dml_did_binary_vs_did_fixture["boot_ci" + bootstrap + "_binary"].values,
            atol=1e-2,
        )


@pytest.mark.ci
def test_nuisance_loss(dml_did_binary_vs_did_fixture):
    assert (
        dml_did_binary_vs_did_fixture["nuisance_loss"].keys() == dml_did_binary_vs_did_fixture["nuisance_loss_binary"].keys()
    )
    for key, value in dml_did_binary_vs_did_fixture["nuisance_loss"].items():
        assert np.allclose(value, dml_did_binary_vs_did_fixture["nuisance_loss_binary"][key], rtol=1e-9, atol=1e-3)


@pytest.mark.ci
def test_sensitivity_elements(dml_did_binary_vs_did_fixture):
    sensitivity_element_names = ["sigma2", "nu2"]
    for sensitivity_element in sensitivity_element_names:
        assert np.allclose(
            dml_did_binary_vs_did_fixture["sensitivity_elements"][sensitivity_element],
            dml_did_binary_vs_did_fixture["sensitivity_elements_binary"][sensitivity_element],
            rtol=1e-9,
            atol=1e-4,
        )
    for sensitivity_element in ["psi_sigma2", "psi_nu2", "riesz_rep"]:
        dml_binary_obj = dml_did_binary_vs_did_fixture["dml_did_binary_obj"]
        scaling = dml_binary_obj.n_obs_subset / dml_binary_obj._dml_data.n_ids
        binary_sensitivity_element = scaling * _get_id_positions(
            dml_did_binary_vs_did_fixture["sensitivity_elements_binary"][sensitivity_element], dml_binary_obj._id_positions
        )
        assert np.allclose(
            dml_did_binary_vs_did_fixture["sensitivity_elements"][sensitivity_element],
            binary_sensitivity_element,
            rtol=1e-9,
            atol=1e-4,
        )


@pytest.mark.ci
def test_sensitivity_params(dml_did_binary_vs_did_fixture):
    for key in ["theta", "se", "ci"]:
        assert np.allclose(
            dml_did_binary_vs_did_fixture["sensitivity_params"][key]["lower"],
            dml_did_binary_vs_did_fixture["sensitivity_params_binary"][key]["lower"],
            rtol=1e-9,
            atol=1e-4,
        )
        assert np.allclose(
            dml_did_binary_vs_did_fixture["sensitivity_params"][key]["upper"],
            dml_did_binary_vs_did_fixture["sensitivity_params_binary"][key]["upper"],
            rtol=1e-9,
            atol=1e-4,
        )

    for key in ["rv", "rva"]:
        assert np.allclose(
            dml_did_binary_vs_did_fixture["sensitivity_params"][key],
            dml_did_binary_vs_did_fixture["sensitivity_params_binary"][key],
            rtol=1e-9,
            atol=1e-4,
        )


@pytest.mark.ci
@pytest.mark.parametrize("in_sample_normalization", [True, False])
def test_did_binary_nu2_fallback_matches_did(in_sample_normalization):
    """Non-positive nu2 fallback in DoubleMLDIDBinary matches DoubleMLDID and stays zero outside id_positions."""
    np.random.seed(3141)
    df = make_did_CS2021(n_obs=500, dgp_type=1, time_type="float")
    dml_panel_data = dml.data.DoubleMLPanelData(
        df, y_col="y", d_cols="d", id_col="id", t_col="t", x_cols=["Z1", "Z2", "Z3", "Z4"]
    )

    dml_args = {
        "ml_g": LinearRegression(),
        "ml_m": LogisticRegression(solver="lbfgs", max_iter=250),
        "n_folds": 2,
        "n_rep": 2,
        "score": "observational",
        "in_sample_normalization": in_sample_normalization,
    }
    dml_did_binary_obj = dml.did.DoubleMLDIDBinary(
        dml_panel_data,
        g_value=dml_panel_data.g_values[0],
        t_value_pre=dml_panel_data.t_values[0],
        t_value_eval=dml_panel_data.t_values[1],
        **dml_args,
    )
    assert dml_did_binary_obj.n_obs_subset < dml_panel_data.n_ids

    control_pos = dml_did_binary_obj.id_positions[dml_did_binary_obj._g_data_subset == 0]
    m_ext = np.full((dml_panel_data.n_ids, 2), 0.5)
    m_ext[control_pos[:10], 0] = 0.97
    m_ext[control_pos[:2], 1] = 0.7

    binary_warn_msg = (
        r"The estimated nu2 for d is not positive\. Re-estimation based on riesz representer \(non-orthogonal\)\."
    )
    with pytest.warns(UserWarning, match=binary_warn_msg):
        dml_did_binary_obj.fit(external_predictions={"d": {"ml_m": m_ext}})

    df_wide = dml_did_binary_obj.data_subset.copy()
    dml_data = dml.data.DoubleMLDIDData(df_wide, y_col="y_diff", d_cols="G_indicator", x_cols=["Z1", "Z2", "Z3", "Z4"])
    dml_did_obj = dml.DoubleMLDID(dml_data, **dml_args)
    ext_predictions = {
        "G_indicator": {
            key: _get_id_positions(dml_did_binary_obj.predictions[key][:, :, 0], dml_did_binary_obj.id_positions)
            for key in ["ml_g0", "ml_g1", "ml_m"]
        }
    }
    did_warn_msg = (
        r"The estimated nu2 for G_indicator is not positive\. Re-estimation based on riesz representer \(non-orthogonal\)\."
    )
    with pytest.warns(UserWarning, match=did_warn_msg):
        dml_did_obj.fit(external_predictions=ext_predictions)

    dml_did_binary_obj.sensitivity_analysis()
    dml_did_obj.sensitivity_analysis()

    scaling = dml_panel_data.n_ids / dml_did_binary_obj.n_obs_subset
    outside_mask = np.ones(dml_panel_data.n_ids, dtype=bool)
    outside_mask[dml_did_binary_obj.id_positions] = False
    assert np.any(outside_mask)

    np.testing.assert_allclose(
        dml_did_binary_obj.sensitivity_elements["nu2"],
        dml_did_obj.sensitivity_elements["nu2"],
        rtol=1e-9,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        dml_did_binary_obj.framework.sensitivity_elements["max_bias"],
        dml_did_obj.framework.sensitivity_elements["max_bias"],
        rtol=1e-9,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        dml_did_binary_obj.sensitivity_elements["psi_nu2"][dml_did_binary_obj.id_positions],
        scaling * dml_did_obj.sensitivity_elements["psi_nu2"],
        rtol=1e-9,
        atol=1e-12,
    )
    np.testing.assert_array_equal(dml_did_binary_obj.sensitivity_elements["psi_nu2"][outside_mask], 0.0)
    np.testing.assert_array_equal(dml_did_binary_obj.framework.sensitivity_elements["psi_max_bias"][outside_mask], 0.0)

    for key in ["theta", "se", "ci"]:
        for bound in ["lower", "upper"]:
            np.testing.assert_allclose(
                dml_did_binary_obj.sensitivity_params[key][bound],
                dml_did_obj.sensitivity_params[key][bound],
                rtol=1e-9,
                atol=1e-9,
            )

    for key in ["rv", "rva"]:
        np.testing.assert_allclose(
            dml_did_binary_obj.sensitivity_params[key],
            dml_did_obj.sensitivity_params[key],
            rtol=1e-9,
            atol=1e-4,
        )
