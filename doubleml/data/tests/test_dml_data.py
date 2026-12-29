from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression

from doubleml import (
    DoubleMLData,
    DoubleMLDIDCS,
    DoubleMLDIDData,
    DoubleMLPanelData,
    DoubleMLPLR,
    DoubleMLRDDData,
    DoubleMLSSM,
    DoubleMLSSMData,
)
from doubleml.data.base_data import DoubleMLBaseData
from doubleml.did.datasets import make_did_SZ2020
from doubleml.irm.datasets import make_ssm_data
from doubleml.plm.datasets import (
    _make_pliv_data,
    make_pliv_CHS2015,
    make_plr_CCDDHNR2018,
)
from doubleml.rdd.datasets import make_simple_rdd_data


class DummyDataClass(DoubleMLBaseData):
    def __init__(self, data):
        DoubleMLBaseData.__init__(self, data)

    @property
    def n_coefs(self):
        return 1


@pytest.mark.ci
def test_doubleml_basedata():
    dummy_dml_data = DummyDataClass(pd.DataFrame(np.zeros((100, 10))))
    assert dummy_dml_data.d_cols[0] == "theta"
    assert dummy_dml_data.n_treat == 1
    assert dummy_dml_data.n_coefs == 1


@pytest.fixture(scope="module")
def dml_data_fixture(generate_data1):
    data = generate_data1
    np.random.seed(3141)
    x_cols = data.columns[data.columns.str.startswith("X")].tolist()

    obj_from_np = DoubleMLData.from_arrays(data.loc[:, x_cols].values, data["y"].values, data["d"].values)

    obj_from_pd = DoubleMLData(data, "y", ["d"], x_cols)

    return {"obj_from_np": obj_from_np, "obj_from_pd": obj_from_pd}


@pytest.mark.ci
def test_dml_data_x(dml_data_fixture):
    assert np.allclose(dml_data_fixture["obj_from_np"].x, dml_data_fixture["obj_from_pd"].x, rtol=1e-9, atol=1e-4)


@pytest.mark.ci
def test_dml_data_y(dml_data_fixture):
    assert np.allclose(dml_data_fixture["obj_from_np"].y, dml_data_fixture["obj_from_pd"].y, rtol=1e-9, atol=1e-4)


@pytest.mark.ci
def test_dml_data_d(dml_data_fixture):
    assert np.allclose(dml_data_fixture["obj_from_np"].d, dml_data_fixture["obj_from_pd"].d, rtol=1e-9, atol=1e-4)


@pytest.mark.ci
def test_obj_vs_from_arrays():
    np.random.seed(3141)
    dml_data = make_plr_CCDDHNR2018(n_obs=100)
    dml_data_from_array = DoubleMLData.from_arrays(
        dml_data.data[dml_data.x_cols], dml_data.data[dml_data.y_col], dml_data.data[dml_data.d_cols]
    )
    assert np.array_equal(dml_data_from_array.data, dml_data.data)

    dml_data = _make_pliv_data(n_obs=100)
    dml_data_from_array = DoubleMLData.from_arrays(
        dml_data.data[dml_data.x_cols],
        dml_data.data[dml_data.y_col],
        dml_data.data[dml_data.d_cols],
        dml_data.data[dml_data.z_cols],
    )
    assert np.array_equal(dml_data_from_array.data, dml_data.data)

    dml_data = make_pliv_CHS2015(n_obs=100, dim_z=5)
    dml_data_from_array = DoubleMLData.from_arrays(
        dml_data.data[dml_data.x_cols],
        dml_data.data[dml_data.y_col],
        dml_data.data[dml_data.d_cols],
        dml_data.data[dml_data.z_cols],
    )
    assert np.array_equal(dml_data_from_array.data, dml_data.data)  # z_cols name differ

    dml_data = make_plr_CCDDHNR2018(n_obs=100)
    df = dml_data.data.copy().iloc[:, :10]
    df.columns = [f"X{i + 1}" for i in np.arange(7)] + ["y", "d1", "d2"]
    dml_data = DoubleMLData(df, "y", ["d1", "d2"], [f"X{i + 1}" for i in np.arange(7)])
    dml_data_from_array = DoubleMLData.from_arrays(
        dml_data.data[dml_data.x_cols], dml_data.data[dml_data.y_col], dml_data.data[dml_data.d_cols]
    )
    assert np.array_equal(dml_data_from_array.data, dml_data.data)

    dml_data = make_did_SZ2020(n_obs=100, cross_sectional_data=False)
    dml_data_from_array = DoubleMLData.from_arrays(
        x=dml_data.data[dml_data.x_cols], y=dml_data.data[dml_data.y_col], d=dml_data.data[dml_data.d_cols]
    )
    assert np.array_equal(dml_data_from_array.data, dml_data.data)

    dml_data = make_did_SZ2020(n_obs=100, cross_sectional_data=True)
    dml_data_from_array = DoubleMLDIDData.from_arrays(
        x=dml_data.data[dml_data.x_cols],
        y=dml_data.data[dml_data.y_col],
        d=dml_data.data[dml_data.d_cols],
        t=dml_data.data[dml_data.t_col],
    )
    assert np.array_equal(dml_data_from_array.data, dml_data.data)

    # check with instrument and time variable
    dml_data = make_did_SZ2020(n_obs=100, cross_sectional_data=True)
    dml_data.data["z"] = dml_data.data["t"]
    dml_data_from_array = DoubleMLDIDData.from_arrays(
        x=dml_data.data[dml_data.x_cols],
        y=dml_data.data[dml_data.y_col],
        d=dml_data.data[dml_data.d_cols],
        z=dml_data.data["z"],
        t=dml_data.data[dml_data.t_col],
    )
    assert np.array_equal(dml_data_from_array.data, dml_data.data)


@pytest.mark.ci
def test_add_vars_in_df():
    # additional variables in the df shouldn't affect results
    np.random.seed(3141)
    df = make_plr_CCDDHNR2018(n_obs=100, return_type="DataFrame")
    dml_data_full_df = DoubleMLData(df, "y", "d", ["X1", "X2", "X3"])
    df_subset = df.loc[:, ["X1", "X2", "X3", "y", "d"]]
    dml_data_subset = DoubleMLData(df_subset, "y", "d", ["X1", "X2", "X3"])
    dml_plr_full_df = DoubleMLPLR(dml_data_full_df, Lasso(), Lasso())
    dml_plr_subset = DoubleMLPLR(dml_data_subset, Lasso(), Lasso(), draw_sample_splitting=False)
    dml_plr_subset.set_sample_splitting(dml_plr_full_df.smpls)
    dml_plr_full_df.fit()
    dml_plr_subset.fit()
    assert np.allclose(dml_plr_full_df.coef, dml_plr_subset.coef, rtol=1e-9, atol=1e-4)
    assert np.allclose(dml_plr_full_df.se, dml_plr_subset.se, rtol=1e-9, atol=1e-4)


@pytest.mark.ci
def test_dml_data_no_instr_no_time_no_selection():
    np.random.seed(3141)
    dml_data = make_plr_CCDDHNR2018(n_obs=100)
    assert dml_data.z is None
    assert dml_data.n_instr == 0

    x, y, d = make_plr_CCDDHNR2018(n_obs=100, return_type="array")
    dml_data = DoubleMLData.from_arrays(x, y, d)
    assert dml_data.z is None
    assert dml_data.n_instr == 0


@pytest.mark.ci
def test_dml_summary_with_time():
    dml_data_did_cs = make_did_SZ2020(n_obs=200, cross_sectional_data=True)
    dml_did_cs = DoubleMLDIDCS(dml_data_did_cs, Lasso(), LogisticRegression())
    assert isinstance(dml_did_cs.__str__(), str)
    assert isinstance(dml_did_cs.summary, pd.DataFrame)

    dml_did_cs.fit()
    assert isinstance(dml_did_cs.__str__(), str)
    assert isinstance(dml_did_cs.summary, pd.DataFrame)


@pytest.mark.ci
def test_dml_summary_with_selection():
    dml_data_ssm = make_ssm_data(n_obs=200)
    dml_ssm = DoubleMLSSM(dml_data_ssm, Lasso(), LogisticRegression(), LogisticRegression())
    assert isinstance(dml_ssm.__str__(), str)
    assert isinstance(dml_ssm.summary, pd.DataFrame)

    dml_ssm.fit()
    assert isinstance(dml_ssm.__str__(), str)
    assert isinstance(dml_ssm.summary, pd.DataFrame)


@pytest.mark.ci
def test_x_cols_setter_defaults():
    df = pd.DataFrame(np.tile(np.arange(4), (4, 1)), columns=["yy", "dd", "xx1", "xx2"])
    dml_data = DoubleMLData(df, y_col="yy", d_cols="dd")
    assert dml_data.x_cols == ["xx1", "xx2"]

    # with instrument
    df = pd.DataFrame(np.tile(np.arange(5), (4, 1)), columns=["yy", "dd", "xx1", "xx2", "zz"])
    dml_data = DoubleMLData(df, y_col="yy", d_cols="dd", z_cols="zz")
    assert dml_data.x_cols == ["xx1", "xx2"]

    # without instrument with time
    df = pd.DataFrame(np.tile(np.arange(5), (4, 1)), columns=["yy", "dd", "xx1", "xx2", "tt"])
    dml_data = DoubleMLDIDData(df, y_col="yy", d_cols="dd", t_col="tt")
    assert dml_data.x_cols == ["xx1", "xx2"]

    # with instrument with time
    df = pd.DataFrame(np.tile(np.arange(6), (4, 1)), columns=["yy", "dd", "xx1", "xx2", "zz", "tt"])
    dml_data = DoubleMLDIDData(df, y_col="yy", d_cols="dd", z_cols="zz", t_col="tt")
    assert dml_data.x_cols == ["xx1", "xx2"]

    # without instrument with selection
    df = pd.DataFrame(np.tile(np.arange(5), (4, 1)), columns=["yy", "dd", "xx1", "xx2", "ss"])
    dml_data = DoubleMLSSMData(df, y_col="yy", d_cols="dd", s_col="ss")
    assert dml_data.x_cols == ["xx1", "xx2"]

    # with instrument with selection
    df = pd.DataFrame(np.tile(np.arange(6), (4, 1)), columns=["yy", "dd", "xx1", "xx2", "zz", "ss"])
    dml_data = DoubleMLSSMData(df, y_col="yy", d_cols="dd", z_cols="zz", s_col="ss")
    assert dml_data.x_cols == ["xx1", "xx2"]


@pytest.mark.ci
def test_x_cols_setter():
    np.random.seed(3141)
    dml_data = make_plr_CCDDHNR2018(n_obs=100)
    orig_x_cols = dml_data.x_cols

    # check that after changing the x_cols, the x array gets updated
    x_comp = dml_data.data[["X1", "X11", "X13"]].values
    dml_data.x_cols = ["X1", "X11", "X13"]
    assert np.array_equal(dml_data.x, x_comp)

    msg = "Invalid covariates x_cols. At least one covariate is no data column."
    with pytest.raises(ValueError, match=msg):
        dml_data.x_cols = ["X1", "X11", "A13"]

    msg = r"The covariates x_cols must be of str or list type \(or None\). " "5 of type <class 'int'> was passed."
    with pytest.raises(TypeError, match=msg):
        dml_data.x_cols = 5

    # check single covariate
    x_comp = dml_data.data[["X13"]].values
    dml_data.x_cols = "X13"
    assert np.array_equal(dml_data.x, x_comp)

    # check setting None brings us back to orig_x_cols
    x_comp = dml_data.data[orig_x_cols].values
    dml_data.x_cols = None
    assert np.array_equal(dml_data.x, x_comp)


@pytest.mark.ci
def test_d_cols_setter():
    np.random.seed(3141)
    dml_data = make_plr_CCDDHNR2018(n_obs=100)
    df = dml_data.data.copy().iloc[:, :10]
    df.columns = [f"X{i + 1}" for i in np.arange(7)] + ["y", "d1", "d2"]
    dml_data = DoubleMLData(df, "y", ["d1", "d2"], [f"X{i + 1}" for i in np.arange(7)])

    # check that after changing d_cols, the d array gets updated
    d_comp = dml_data.data["d2"].values
    dml_data.d_cols = ["d2", "d1"]
    assert np.array_equal(dml_data.d, d_comp)

    msg = r"Invalid treatment variable\(s\) d_cols. At least one treatment variable is no data column."
    with pytest.raises(ValueError, match=msg):
        dml_data.d_cols = ["d1", "d13"]
    with pytest.raises(ValueError, match=msg):
        dml_data.d_cols = "d13"

    msg = r"The treatment variable\(s\) d_cols must be of str or list type. " "5 of type <class 'int'> was passed."
    with pytest.raises(TypeError, match=msg):
        dml_data.d_cols = 5

    # check single treatment variable
    d_comp = dml_data.data["d2"].values
    dml_data.d_cols = "d2"
    assert np.array_equal(dml_data.d, d_comp)
    assert dml_data.n_treat == 1


@pytest.mark.ci
def test_z_cols_setter():
    np.random.seed(3141)
    dml_data = make_plr_CCDDHNR2018(n_obs=100)
    df = dml_data.data.copy().iloc[:, :10]
    df.columns = [f"X{i + 1}" for i in np.arange(4)] + [f"z{i + 1}" for i in np.arange(3)] + ["y", "d1", "d2"]
    dml_data = DoubleMLData(df, "y", ["d1", "d2"], [f"X{i + 1}" for i in np.arange(4)], [f"z{i + 1}" for i in np.arange(3)])

    # check that after changing z_cols, the z array gets updated
    z_comp = dml_data.data[["z1", "z2"]].values
    dml_data.z_cols = ["z1", "z2"]
    assert np.array_equal(dml_data.z, z_comp)

    msg = r"Invalid instrumental variable\(s\) z_cols. At least one instrumental variable is no data column."
    with pytest.raises(ValueError, match=msg):
        dml_data.z_cols = ["z1", "a13"]
    with pytest.raises(ValueError, match=msg):
        dml_data.z_cols = "a13"

    msg = (
        r"The instrumental variable\(s\) z_cols must be of str or list type \(or None\). "
        "5 of type <class 'int'> was passed."
    )
    with pytest.raises(TypeError, match=msg):
        dml_data.z_cols = 5

    # check single instrument
    z_comp = dml_data.data[["z2"]].values
    dml_data.z_cols = "z2"
    assert np.array_equal(dml_data.z, z_comp)

    # check None
    dml_data.z_cols = None
    assert dml_data.n_instr == 0
    assert dml_data.z is None


@pytest.mark.ci
def test_t_col_setter():
    np.random.seed(3141)
    df = make_did_SZ2020(n_obs=100, cross_sectional_data=True, return_type=pd.DataFrame)
    df["t_new"] = np.ones(shape=(100,))
    dml_data = DoubleMLDIDData(df, "y", "d", x_cols=[f"Z{i + 1}" for i in np.arange(4)], t_col="t")

    # check that after changing t_col, the t array gets updated
    t_comp = dml_data.data["t_new"].values
    dml_data.t_col = "t_new"
    assert np.array_equal(dml_data.t, t_comp)

    msg = r"Invalid time variable t_col. a13 is no data column."
    with pytest.raises(ValueError, match=msg):
        dml_data.t_col = "a13"

    msg = r"The time variable t_col must be of str type \(or None\). " "5 of type <class 'int'> was passed."
    with pytest.raises(TypeError, match=msg):
        dml_data.t_col = 5

    # check None
    dml_data.t_col = None
    assert dml_data.t is None


@pytest.mark.ci
def test_s_col_setter():
    np.random.seed(3141)
    df = make_ssm_data(n_obs=100, return_type=pd.DataFrame)
    df["s_new"] = np.ones(shape=(100,))
    dml_data = DoubleMLSSMData(df, "y", "d", x_cols=[f"X{i + 1}" for i in np.arange(4)], s_col="s")

    # check that after changing s_col, the s array gets updated
    s_comp = dml_data.data["s_new"].values
    dml_data.s_col = "s_new"
    assert np.array_equal(dml_data.s, s_comp)

    msg = r"Invalid selection variable s_col. a13 is no data column."
    with pytest.raises(ValueError, match=msg):
        dml_data.s_col = "a13"

    msg = r"The selection variable s_col must be of str type \(or None\). " "5 of type <class 'int'> was passed."
    with pytest.raises(TypeError, match=msg):
        dml_data.s_col = 5

    # check None
    dml_data.s_col = None
    assert dml_data.s is None


@pytest.fixture
def ssm_rollback_data():
    np.random.seed(3141)
    df = make_ssm_data(n_obs=100, return_type=pd.DataFrame)
    df["s_nan"] = 1.0
    df.loc[0, "s_nan"] = np.nan
    x_cols = [f"X{i + 1}" for i in np.arange(4)]
    return DoubleMLSSMData(df, "y", "d", x_cols=x_cols, z_cols="X5", cluster_cols="X6", s_col="s")


@pytest.mark.ci
@pytest.mark.parametrize(
    ("s_col", "msg"),
    [
        ("y", r"outcome variable \(``y_col``\) and selection variable \(``s_col``\)"),
        ("d", r"treatment variable \(``d_cols``\) and selection variable \(``s_col``\)"),
        ("X1", r"covariate \(``x_cols``\) and selection variable \(``s_col``\)"),
        ("X5", r"instrumental variable \(``z_cols``\) and selection variable \(``s_col``\)"),
        ("X6", r"cluster variable\(s\) \(``cluster_cols``\) and selection variable \(``s_col``\)"),
        ("s_nan", r"Input contains NaN"),
    ],
)
def test_s_col_reassignment_rollback(ssm_rollback_data, s_col, msg):
    """A rejected s_col reassignment raises and keeps the previous selection variable."""
    dml_data = ssm_rollback_data
    expected_s = dml_data.s.copy()
    with pytest.raises(ValueError, match=msg):
        dml_data.s_col = s_col
    assert dml_data.s_col == "s"
    np.testing.assert_array_equal(dml_data.s, expected_s)
    # later setters re-run the disjoint check and must not be affected by the rejected value
    dml_data.x_cols = ["X4", "X3", "X2", "X1"]
    assert dml_data.x_cols == ["X4", "X3", "X2", "X1"]


@pytest.mark.ci
@pytest.mark.parametrize(
    ("init_kwargs", "attr", "value"),
    [
        ({}, "y_col", "col_nan"),
        ({}, "d_cols", "col_nan"),
        ({}, "x_cols", ["x1", "col_nan"]),
        ({}, "z_cols", "col_nan"),
        ({"x_cols": ["x1", "col_nan"], "force_all_x_finite": False}, "force_all_x_finite", True),
        (
            {"d_cols": ["d1", "col_nan"], "force_all_x_finite": False, "force_all_d_finite": False},
            "force_all_d_finite",
            True,
        ),
        (
            {"d_cols": ["d1", "col_nan"], "use_other_treat_as_covariate": False, "force_all_d_finite": False},
            "use_other_treat_as_covariate",
            True,
        ),
    ],
    ids=["y_col", "d_cols", "x_cols", "z_cols", "force_all_x_finite", "force_all_d_finite", "use_other_treat_as_covariate"],
)
def test_base_setter_reassignment_rollback(init_kwargs, attr, value):
    """A reassignment rejected while updating the data arrays raises and keeps the previous value and arrays."""
    np.random.seed(3141)
    df = pd.DataFrame(np.random.normal(size=(50, 6)), columns=["y", "d1", "d2", "x1", "x2", "z"])
    df["col_nan"] = 1.0
    df.loc[0, "col_nan"] = np.nan
    kwargs = {"y_col": "y", "d_cols": ["d1", "d2"], "x_cols": ["x1", "x2"], "z_cols": "z"} | init_kwargs
    dml_data = DoubleMLData(df, **kwargs)
    expected_value = getattr(dml_data, attr)
    expected_arrays = {name: getattr(dml_data, name).copy() for name in ["y", "d", "x", "z"]}
    with pytest.raises(ValueError, match=r"Input contains NaN"):
        setattr(dml_data, attr, value)
    assert getattr(dml_data, attr) == expected_value
    for name, expected in expected_arrays.items():
        np.testing.assert_array_equal(getattr(dml_data, name), expected)
    # later setters re-run the checks and must not be affected by the rejected value
    dml_data.x_cols = dml_data.x_cols[::-1]


@pytest.mark.ci
@pytest.mark.parametrize(
    ("attr", "value", "init_kwargs", "expected_outcome", "expected_treats"),
    [
        ("y_col", "y_bin", {}, True, {"d_cont": False}),
        ("y_col", "y_cont", {"y_col": "y_bin"}, False, {"d_cont": False}),
        ("d_cols", "d_bin", {}, False, {"d_bin": True}),
        ("d_cols", ["d_bin", "d_cont"], {}, False, {"d_bin": True, "d_cont": False}),
        ("force_all_d_finite", True, {"d_cols": "d_bin", "force_all_d_finite": False}, False, {"d_bin": True}),
        ("force_all_d_finite", "allow-nan", {"d_cols": "d_bin"}, False, {"d_bin": False}),
    ],
    ids=[
        "y_cont_to_binary",
        "y_binary_to_cont",
        "d_cont_to_binary",
        "d_single_to_multiple",
        "d_finite_false_to_true",
        "d_finite_true_to_allow_nan",
    ],
)
def test_base_setter_reassignment_updates_binary_flags(attr, value, init_kwargs, expected_outcome, expected_treats):
    """Successful reassignments update binary flags."""
    np.random.seed(3141)
    df = pd.DataFrame(
        {
            "y_cont": np.random.normal(size=50),
            "y_bin": np.random.binomial(1, 0.5, size=50).astype(float),
            "d_cont": np.random.normal(size=50),
            "d_bin": np.random.binomial(1, 0.5, size=50).astype(float),
            "x1": np.random.normal(size=50),
        }
    )
    kwargs = {"y_col": "y_cont", "d_cols": "d_cont", "x_cols": ["x1"]} | init_kwargs
    dml_data = DoubleMLData(df, **kwargs)
    setattr(dml_data, attr, value)

    assert dml_data.binary_outcome == expected_outcome
    pd.testing.assert_series_equal(dml_data.binary_treats, pd.Series(expected_treats, dtype=bool))

    if attr == "d_cols" and value == "d_bin":
        DoubleMLPLR(dml_data, LinearRegression(), LogisticRegression(), n_folds=2)


@pytest.mark.ci
@pytest.mark.parametrize(
    ("attr", "value", "exc", "match"),
    [
        ("y_col", "d_bin", ValueError, r"outcome variable .* treatment variable"),
        ("d_cols", "y_cont", ValueError, r"outcome variable .* treatment variable"),
        ("y_col", "str_col", TypeError, r"unsupported operand type"),
        ("d_cols", "str_col", TypeError, r"unsupported operand type"),
        ("y_col", "cplx_col", ValueError, r"Complex data not supported"),
        ("d_cols", "cplx_col", ValueError, r"Complex data not supported"),
    ],
    ids=["y_disjoint", "d_disjoint", "y_string", "d_string", "y_complex", "d_complex"],
)
def test_base_setter_reassignment_keeps_binary_flags_on_error(attr, value, exc, match):
    """A reassignment rejected as at construction keeps the previous value, arrays and binary flags."""
    np.random.seed(3141)
    df = pd.DataFrame(
        {
            "y_cont": np.random.normal(size=50),
            "d_bin": np.random.binomial(1, 0.5, size=50).astype(float),
            "x1": np.random.normal(size=50),
            "str_col": ["0", "1"] * 25,
            "cplx_col": np.random.normal(size=50) + 1j,
        }
    )
    kwargs = {"y_col": "y_cont", "d_cols": "d_bin", "x_cols": ["x1"]}
    with pytest.raises(exc, match=match):
        DoubleMLData(df, **(kwargs | {attr: value}))

    dml_data = DoubleMLData(df, **kwargs)
    expected_y_col = dml_data.y_col
    expected_d_cols = dml_data.d_cols.copy()
    expected_binary_outcome = dml_data.binary_outcome
    expected_binary_treats = dml_data.binary_treats.copy()
    expected_y = dml_data.y.copy()
    expected_d = dml_data.d.copy()

    with pytest.raises(exc, match=match):
        setattr(dml_data, attr, value)

    assert dml_data.y_col == expected_y_col
    assert dml_data.d_cols == expected_d_cols
    assert dml_data.binary_outcome == expected_binary_outcome
    pd.testing.assert_series_equal(dml_data.binary_treats, expected_binary_treats)
    np.testing.assert_array_equal(dml_data.y, expected_y)
    np.testing.assert_array_equal(dml_data.d, expected_d)


@pytest.mark.ci
def test_panel_d_cols_reassignment_rejects_datetime_static_treatment():
    """A static panel rejects a datetime treatment on reassignment as at construction and keeps its state."""
    np.random.seed(3141)
    data = pd.DataFrame(
        {
            "id": np.repeat(np.arange(4), 3),
            "t": np.tile(np.arange(3), 4),
            "y": np.random.normal(size=12),
            "d": np.repeat([0, 1, 0, 1], 3),
            "g": np.repeat(pd.date_range("2020-01-01", periods=4), 3),
            "x": np.random.normal(size=12),
        }
    )
    kwargs = {"t_col": "t", "id_col": "id", "x_cols": "x", "static_panel": True, "datetime_unit": "D"}
    msg = r"cannot perform __pow__"
    with pytest.raises(TypeError, match=msg):
        DoubleMLPanelData(data, "y", "g", **kwargs)

    dml_data = DoubleMLPanelData(data, "y", "d", **kwargs)
    with pytest.raises(TypeError, match=msg):
        dml_data.d_cols = "g"

    assert dml_data.d_cols == ["d"]
    pd.testing.assert_series_equal(dml_data.binary_treats, pd.Series({"d": True}, dtype=bool))
    np.testing.assert_array_equal(dml_data.g_values, [0, 1])


@pytest.mark.ci
def test_rdd_data_score_col():
    """An invalid score_col raises at construction; a valid one is used as score and not as a covariate."""
    np.random.seed(3141)
    data = make_simple_rdd_data(n_obs=100)
    x_cols = [f"x{i}" for i in range(data["X"].shape[1])]
    df = pd.DataFrame(np.column_stack((data["Y"], data["D"], data["score"], data["X"])), columns=["y", "d", "score"] + x_cols)

    dml_data = DoubleMLRDDData(df, "y", "d", score_col="score")
    assert dml_data.x_cols == x_cols
    assert np.array_equal(dml_data.score, df["score"].values)

    msg = r"Invalid score variable score_col. s is no data column."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLRDDData(df, "y", "d", score_col="s")


@pytest.mark.ci
def test_rdd_score_col_setter():
    """The score_col setter validates the column and keeps it disjoint from the covariates."""
    np.random.seed(3141)
    data = make_simple_rdd_data(n_obs=100)
    x_cols = [f"x{i}" for i in range(data["X"].shape[1])]
    df = pd.DataFrame(np.column_stack((data["Y"], data["D"], data["score"], data["X"])), columns=["y", "d", "score"] + x_cols)
    dml_data = DoubleMLRDDData(df, "y", "d", score_col="score", x_cols=x_cols[1:])

    dml_data.score_col = "x0"
    assert np.array_equal(dml_data.score, df["x0"].values)

    msg = r"Invalid score variable score_col. s is no data column."
    with pytest.raises(ValueError, match=msg):
        dml_data.score_col = "s"

    msg = r"At least one variable/column is set as covariate \(``x_cols``\) and score variable \(``score_col``\)."
    with pytest.raises(ValueError, match=msg):
        dml_data.score_col = "x1"


def _make_rdd_df(n_obs=100):
    """Build an RDD DataFrame with columns ``y``, ``d``, ``score`` and covariates ``x0, x1, ...``."""
    np.random.seed(3141)
    data = make_simple_rdd_data(n_obs=n_obs)
    x_cols = [f"x{i}" for i in range(data["X"].shape[1])]
    df = pd.DataFrame(np.column_stack((data["Y"], data["D"], data["score"], data["X"])), columns=["y", "d", "score"] + x_cols)
    return df, x_cols


@pytest.mark.ci
@pytest.mark.parametrize(("n_data", "n_score"), [(50, 40), (40, 50)])
def test_rdd_from_arrays_inconsistent_lengths(n_data, n_score):
    """RDD from_arrays rejects a score array that is shorter or longer than x, y and d."""
    np.random.seed(3141)
    data = make_simple_rdd_data(n_obs=50)

    msg = rf"Found input variables with inconsistent numbers of samples: \[{n_data}, {n_data}, {n_data}, {n_score}\]"
    with pytest.raises(ValueError, match=msg):
        DoubleMLRDDData.from_arrays(data["X"][:n_data], data["Y"][:n_data], data["D"][:n_data], score=data["score"][:n_score])


@pytest.mark.ci
@pytest.mark.parametrize(("n_data", "n_s"), [(50, 40), (40, 50)])
def test_ssm_from_arrays_inconsistent_lengths(n_data, n_s):
    """SSM from_arrays rejects a selection array that is shorter or longer than x, y and d."""
    np.random.seed(3141)
    x, y, d, _, s = make_ssm_data(n_obs=50, dim_x=5, return_type="array")

    msg = rf"Found input variables with inconsistent numbers of samples: \[{n_data}, {n_data}, {n_data}, {n_s}\]"
    with pytest.raises(ValueError, match=msg):
        DoubleMLSSMData.from_arrays(x[:n_data], y[:n_data], d[:n_data], s=s[:n_s])


@pytest.mark.ci
@pytest.mark.parametrize(("invalid_score", "msg"), [(np.nan, "Input contains NaN"), (np.inf, "Input contains infinity")])
def test_rdd_data_invalid_score(invalid_score, msg):
    """RDD data rejects non-finite score values at construction."""
    df, _ = _make_rdd_df()
    df.loc[0, "score"] = invalid_score

    with pytest.raises(ValueError, match=msg):
        DoubleMLRDDData(df, "y", "d", score_col="score")


@pytest.mark.ci
@pytest.mark.parametrize(("invalid_value", "msg"), [(np.nan, "Input contains NaN"), (np.inf, "Input contains infinity")])
def test_rdd_score_col_setter_invalid_score(invalid_value, msg):
    """The RDD score_col setter rejects a non-finite column and keeps the previous score variable."""
    df, x_cols = _make_rdd_df()
    df.loc[0, "x0"] = invalid_value
    dml_data = DoubleMLRDDData(df, "y", "d", score_col="score", x_cols=x_cols[1:])

    with pytest.raises(ValueError, match=msg):
        dml_data.score_col = "x0"
    assert dml_data.score_col == "score"
    assert np.array_equal(dml_data.score, df["score"].values)


@pytest.mark.ci
def test_rdd_score_col_setter_overlap_keeps_previous_score():
    """A score_col that overlaps the covariates raises and keeps the previous score variable."""
    df, x_cols = _make_rdd_df()
    dml_data = DoubleMLRDDData(df, "y", "d", score_col="score", x_cols=x_cols)

    msg = r"At least one variable/column is set as covariate \(``x_cols``\) and score variable \(``score_col``\)."
    with pytest.raises(ValueError, match=msg):
        dml_data.score_col = "x0"
    assert dml_data.score_col == "score"
    assert np.array_equal(dml_data.score, df["score"].values)


@pytest.mark.ci
def test_y_col_setter():
    np.random.seed(3141)
    dml_data = make_plr_CCDDHNR2018(n_obs=100)
    df = dml_data.data.copy().iloc[:, :10]
    df.columns = [f"X{i + 1}" for i in np.arange(7)] + ["y", "y123", "d"]
    dml_data = DoubleMLData(df, "y", "d", [f"X{i + 1}" for i in np.arange(7)])

    # check that after changing y_col, the y array gets updated
    y_comp = dml_data.data["y123"].values
    dml_data.y_col = "y123"
    assert np.array_equal(dml_data.y, y_comp)

    msg = r"Invalid outcome variable y_col. d13 is no data column."
    with pytest.raises(ValueError, match=msg):
        dml_data.y_col = "d13"

    msg = r"The outcome variable y_col must be of str type. " "5 of type <class 'int'> was passed."
    with pytest.raises(TypeError, match=msg):
        dml_data.y_col = 5


@pytest.mark.ci
def test_use_other_treat_as_covariate():
    np.random.seed(3141)
    dml_data = make_plr_CCDDHNR2018(n_obs=100)
    df = dml_data.data.copy().iloc[:, :10]
    df.columns = [f"X{i + 1}" for i in np.arange(7)] + ["y", "d1", "d2"]
    dml_data = DoubleMLData(df, "y", ["d1", "d2"], [f"X{i + 1}" for i in np.arange(7)], use_other_treat_as_covariate=True)
    dml_data.set_x_d("d1")
    assert np.array_equal(dml_data.d, df["d1"].values)
    assert np.array_equal(dml_data.x, df[[f"X{i + 1}" for i in np.arange(7)] + ["d2"]].values)
    dml_data.set_x_d("d2")
    assert np.array_equal(dml_data.d, df["d2"].values)
    assert np.array_equal(dml_data.x, df[[f"X{i + 1}" for i in np.arange(7)] + ["d1"]].values)

    dml_data = DoubleMLData(df, "y", ["d1", "d2"], [f"X{i + 1}" for i in np.arange(7)], use_other_treat_as_covariate=False)
    dml_data.set_x_d("d1")
    assert np.array_equal(dml_data.d, df["d1"].values)
    assert np.array_equal(dml_data.x, df[[f"X{i + 1}" for i in np.arange(7)]].values)
    dml_data.set_x_d("d2")
    assert np.array_equal(dml_data.d, df["d2"].values)
    assert np.array_equal(dml_data.x, df[[f"X{i + 1}" for i in np.arange(7)]].values)

    dml_data.use_other_treat_as_covariate = True
    assert np.array_equal(dml_data.d, df["d1"].values)
    assert np.array_equal(dml_data.x, df[[f"X{i + 1}" for i in np.arange(7)] + ["d2"]].values)

    msg = "use_other_treat_as_covariate must be True or False. Got 1."
    with pytest.raises(TypeError, match=msg):
        _ = DoubleMLData(df, "y", ["d1", "d2"], [f"X{i + 1}" for i in np.arange(7)], use_other_treat_as_covariate=1)

    msg = "Invalid treatment_var. d3 is not in d_cols."
    with pytest.raises(ValueError, match=msg):
        dml_data.set_x_d("d3")

    msg = r"treatment_var must be of str type. \['d1', 'd2'\] of type <class 'list'> was passed."
    with pytest.raises(TypeError, match=msg):
        dml_data.set_x_d(["d1", "d2"])


@pytest.mark.ci
def test_disjoint_sets():
    np.random.seed(3141)
    df = pd.DataFrame(np.tile(np.arange(6), (4, 1)), columns=["yy", "dd1", "xx1", "xx2", "zz", "tt"])

    msg = (
        r"At least one variable/column is set as treatment variable \(``d_cols``\) and as covariate\(``x_cols``\). "
        "Consider using parameter ``use_other_treat_as_covariate``."
    )
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData(df, y_col="yy", d_cols=["dd1", "xx1"], x_cols=["xx1", "xx2"])
    msg = "yy cannot be set as outcome variable ``y_col`` and treatment variable in ``d_cols``"
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData(df, y_col="yy", d_cols=["dd1", "yy"], x_cols=["xx1", "xx2"])
    msg = "yy cannot be set as outcome variable ``y_col`` and covariate in ``x_cols``"
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData(df, y_col="yy", d_cols=["dd1"], x_cols=["xx1", "yy", "xx2"])

    # instrumental variable
    msg = r"At least one variable/column is set as outcome variable \(``y_col``\) and instrumental variable \(``z_cols``\)."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData(df, y_col="yy", d_cols=["dd1"], x_cols=["xx1", "xx2"], z_cols="yy")
    msg = r"At least one variable/column is set as treatment variable \(``d_cols``\) and instrumental variable \(``z_cols``\)."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData(df, y_col="yy", d_cols=["dd1"], x_cols=["xx1", "xx2"], z_cols=["dd1"])
    msg = r"At least one variable/column is set as covariate \(``x_cols``\) and instrumental variable \(``z_cols``\)."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData(df, y_col="yy", d_cols=["dd1"], x_cols=["xx1", "xx2"], z_cols="xx2")

    # time variable
    msg = r"At least one variable/column is set as outcome variable \(``y_col``\) and time variable \(``t_col``\)."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLDIDData(df, y_col="yy", d_cols=["dd1"], x_cols=["xx1", "xx2"], t_col="yy")
    msg = r"At least one variable/column is set as treatment variable \(``d_cols``\) and time variable \(``t_col``\)."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLDIDData(df, y_col="yy", d_cols=["dd1"], x_cols=["xx1", "xx2"], t_col="dd1")
    msg = r"At least one variable/column is set as covariate \(``x_cols``\) and time variable \(``t_col``\)."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLDIDData(df, y_col="yy", d_cols=["dd1"], x_cols=["xx1", "xx2"], t_col="xx2")
    msg = r"At least one variable/column is set as instrumental variable \(``z_cols``\) and time variable \(``t_col``\)."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLDIDData(df, y_col="yy", d_cols=["dd1"], x_cols=["xx1", "xx2"], z_cols="zz", t_col="zz")

    # score or selection variable
    msg = r"At least one variable/column is set as outcome variable \(``y_col``\) and selection variable \(``s_col``\)."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLSSMData(df, y_col="yy", d_cols=["dd1"], x_cols=["xx1", "xx2"], s_col="yy")
    msg = r"At least one variable/column is set as treatment variable \(``d_cols``\) " r"and selection variable \(``s_col``\)."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLSSMData(df, y_col="yy", d_cols=["dd1"], x_cols=["xx1", "xx2"], s_col="dd1")
    msg = r"At least one variable/column is set as covariate \(``x_cols``\) and selection variable \(``s_col``\)."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLSSMData(df, y_col="yy", d_cols=["dd1"], x_cols=["xx1", "xx2"], s_col="xx2")
    msg = (
        r"At least one variable/column is set as instrumental variable \(``z_cols``\) "
        r"and selection variable \(``s_col``\)."
    )
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLSSMData(df, y_col="yy", d_cols=["dd1"], x_cols=["xx1", "xx2"], z_cols="zz", s_col="zz")


@pytest.mark.ci
def test_duplicates():
    np.random.seed(3141)
    dml_data = make_plr_CCDDHNR2018(n_obs=100)

    msg = r"Invalid treatment variable\(s\) d_cols: Contains duplicate values."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData(dml_data.data, y_col="y", d_cols=["d", "d", "X1"], x_cols=["X3", "X2"])
    with pytest.raises(ValueError, match=msg):
        dml_data.d_cols = ["d", "d", "X1"]

    msg = "Invalid covariates x_cols: Contains duplicate values."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData(dml_data.data, y_col="y", d_cols=["d"], x_cols=["X3", "X2", "X3"])
    with pytest.raises(ValueError, match=msg):
        dml_data.x_cols = ["X3", "X2", "X3"]

    msg = r"Invalid instrumental variable\(s\) z_cols: Contains duplicate values."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData(dml_data.data, y_col="y", d_cols=["d"], x_cols=["X3", "X2"], z_cols=["X15", "X12", "X12", "X15"])
    with pytest.raises(ValueError, match=msg):
        dml_data.z_cols = ["X15", "X12", "X12", "X15"]

    msg = "Invalid pd.DataFrame: Contains duplicate column names."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData(
            pd.DataFrame(np.zeros((100, 5)), columns=["y", "d", "X3", "X2", "y"]), y_col="y", d_cols=["d"], x_cols=["X3", "X2"]
        )


@pytest.mark.ci
def test_dml_datatype():
    data_array = np.zeros((100, 10))
    # msg = ('data must be of pd.DataFrame type. '
    #        f'{str(data_array)} of type {str(type(data_array))} was passed.')
    with pytest.raises(TypeError):
        _ = DoubleMLData(data_array, y_col="y", d_cols=["d"], x_cols=["X3", "X2"])


@pytest.mark.ci
def test_dml_data_w_missings(generate_data_irm_w_missings):
    x, y, d = generate_data_irm_w_missings

    dml_data = DoubleMLData.from_arrays(x, y, d, force_all_x_finite=False)

    _ = DoubleMLData.from_arrays(x, y, d, force_all_x_finite="allow-nan")

    msg = r"Input contains NaN."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData.from_arrays(x, y, d, force_all_x_finite=True)

    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData.from_arrays(x, x[:, 0], d, force_all_x_finite=False)

    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData.from_arrays(x, y, x[:, 0], force_all_x_finite=False)

    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData.from_arrays(x, y, d, x[:, 0], force_all_x_finite=False)

    msg = r"Input contains infinity or a value too large for dtype\('float64'\)."
    xx = np.copy(x)
    xx[0, 0] = np.inf
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData.from_arrays(xx, y, d, force_all_x_finite="allow-nan")

    msg = "Invalid force_all_x_finite. force_all_x_finite must be True, False or 'allow-nan'."
    with pytest.raises(TypeError, match=msg):
        _ = DoubleMLData.from_arrays(xx, y, d, force_all_x_finite=1)
    with pytest.raises(TypeError, match=msg):
        _ = DoubleMLData(dml_data.data, y_col="y", d_cols="d", force_all_x_finite=1)

    msg = "Invalid force_all_x_finite allownan. force_all_x_finite must be True, False or 'allow-nan'."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData.from_arrays(xx, y, d, force_all_x_finite="allownan")
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData(dml_data.data, y_col="y", d_cols="d", force_all_x_finite="allownan")

    msg = r"Input contains NaN."
    with pytest.raises(ValueError, match=msg):
        dml_data.force_all_x_finite = True
    # the rejected value is not kept
    assert dml_data.force_all_x_finite is False

    dml_data.force_all_x_finite = False
    assert dml_data.force_all_x_finite is False
    dml_data.force_all_x_finite = "allow-nan"
    assert dml_data.force_all_x_finite == "allow-nan"


@pytest.mark.ci
def test_dml_data_w_missing_d(generate_data1):
    data = generate_data1
    np.random.seed(3141)
    x_cols = data.columns[data.columns.str.startswith("X")].tolist()

    pd_args = {
        "data": data,
        "y_col": "y",
        "d_cols": ["d"],
        "x_cols": x_cols,
    }
    dml_data = DoubleMLData(force_all_d_finite=True, **pd_args)

    data["d"] = np.nan
    dml_data3 = DoubleMLData(force_all_d_finite="allow-nan", **pd_args)
    assert not dml_data3.binary_treats.any()

    np_args = {
        "x": data.loc[:, x_cols].values,
        "y": data["y"].values,
        "d": data["d"].values,
    }
    for force_all_d_finite in ["allow-nan", False]:
        dml_data_from_arrays = DoubleMLData.from_arrays(force_all_d_finite=force_all_d_finite, **np_args)
        dml_data_from_constructor = DoubleMLData(force_all_d_finite=force_all_d_finite, **pd_args)
        assert np.array_equal(dml_data_from_arrays.d, dml_data_from_constructor.d, equal_nan=True)
        assert np.array_equal(dml_data_from_arrays.binary_treats, dml_data_from_constructor.binary_treats)

    msg = r"Input contains NaN."
    with pytest.raises(ValueError, match=msg):
        dml_data2 = DoubleMLData(force_all_d_finite=False, **pd_args)
        dml_data2.force_all_d_finite = True
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData.from_arrays(force_all_d_finite=True, **np_args)
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData(force_all_d_finite=True, **pd_args)

    data["d"] = np.inf
    np_args = {
        "x": data.loc[:, x_cols].values,
        "y": data["y"].values,
        "d": data["d"].values,
    }
    msg = r"Input contains infinity or a value too large for dtype\('float64'\)."
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData.from_arrays(force_all_d_finite=True, **np_args)
    with pytest.raises(ValueError, match=msg):
        _ = DoubleMLData(force_all_d_finite=True, **pd_args)

    msg = "Invalid force_all_d_finite. force_all_d_finite must be True, False or 'allow-nan'."
    with pytest.raises(TypeError, match=msg):
        _ = DoubleMLData(force_all_d_finite=1, **pd_args)
    with pytest.raises(TypeError, match=msg):
        _ = DoubleMLData.from_arrays(force_all_d_finite=1, **np_args)

    data["d"] = 1.0
    assert dml_data.force_all_d_finite is True
    dml_data.force_all_d_finite = False
    assert dml_data.force_all_d_finite is False
    dml_data.force_all_d_finite = "allow-nan"
    assert dml_data.force_all_d_finite == "allow-nan"


@pytest.mark.ci
def test_property_setter_rollback_on_validation_failure():
    """Test that property setters don't mutate the object if validation fails."""
    np.random.seed(3141)
    dml_data = make_plr_CCDDHNR2018(n_obs=100)

    # Store original values
    original_y_col = dml_data.y_col
    original_d_cols = dml_data.d_cols.copy()
    original_x_cols = dml_data.x_cols.copy()
    original_z_cols = dml_data.z_cols

    # Test y_col setter - try to set y_col to a value that's already in d_cols
    with pytest.raises(
        ValueError, match=r"d cannot be set as outcome variable ``y_col`` and treatment variable in ``d_cols``"
    ):
        dml_data.y_col = "d"
    # Object should remain unchanged
    assert dml_data.y_col == original_y_col

    # Test d_cols setter - try to set d_cols to include the outcome variable
    with pytest.raises(
        ValueError, match=r"y cannot be set as outcome variable ``y_col`` and treatment variable in ``d_cols``"
    ):
        dml_data.d_cols = ["y", "d"]
    # Object should remain unchanged
    assert dml_data.d_cols == original_d_cols

    # Test x_cols setter - try to set x_cols to include the outcome variable
    with pytest.raises(ValueError, match=r"y cannot be set as outcome variable ``y_col`` and covariate in ``x_cols``"):
        dml_data.x_cols = ["X1", "y", "X2"]
    # Object should remain unchanged
    assert dml_data.x_cols == original_x_cols

    # Test z_cols setter - try to set z_cols to include the outcome variable
    msg = r"At least one variable/column is set as outcome variable \(``y_col``\) and instrumental variable \(``z_cols``\)"
    with pytest.raises(ValueError, match=msg):
        dml_data.z_cols = ["y"]
    # Object should remain unchanged
    assert dml_data.z_cols == original_z_cols


@pytest.mark.ci
def test_dml_data_decimal_to_float_conversion():
    """Test that Decimal type columns are converted to float for y and d."""
    n_obs = 100
    data = {
        "y": [Decimal(i * 0.1) for i in range(n_obs)],
        "d": [Decimal(i * 0.05) for i in range(n_obs)],
        "x": [Decimal(i) for i in range(n_obs)],
        "z": [Decimal(i * 2) for i in range(n_obs)],
    }
    df = pd.DataFrame(data)

    dml_data = DoubleMLData(df, y_col="y", d_cols="d", x_cols="x", z_cols="z")

    assert dml_data.y.dtype == np.float64, f"Expected y to be float64, got {dml_data.y.dtype}"
    assert dml_data.d.dtype == np.float64, f"Expected d to be float64, got {dml_data.d.dtype}"
    assert dml_data.z.dtype == np.float64, f"Expected z to be float64, got {dml_data.z.dtype}"
    # x is not converted to float, so its dtype remains Decimal
    assert dml_data.x.dtype == Decimal

    expected_y = np.array([float(Decimal(i * 0.1)) for i in range(n_obs)])
    expected_d = np.array([float(Decimal(i * 0.05)) for i in range(n_obs)])
    expected_z = np.array([float(Decimal(i * 2)) for i in range(n_obs)]).reshape(-1, 1)

    np.testing.assert_array_almost_equal(dml_data.y, expected_y)
    np.testing.assert_array_almost_equal(dml_data.d, expected_d)
    np.testing.assert_array_almost_equal(dml_data.z, expected_z)
