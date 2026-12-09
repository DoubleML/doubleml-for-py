"""Test the NaN, infinity and boundary handling of the range checks in doubleml.utils._checks."""

import math

import pytest

from doubleml.utils._checks import _check_float, _check_in_zero_one, _check_trimming

# (include_zero, include_one, interval in the error message, 0.0 accepted, 1.0 accepted)
_ZERO_ONE_MODES = [
    (True, True, r"\[0,1\]", True, True),
    (False, True, r"\(0,1\]", False, True),
    (True, False, r"\[0,1\)", True, False),
    (False, False, r"\(0,1\)", False, False),
]


@pytest.mark.ci
@pytest.mark.parametrize(("include_zero", "include_one", "interval", "zero_ok", "one_ok"), _ZERO_ONE_MODES)
def test_check_in_zero_one_rejects_nan(
    include_zero: bool, include_one: bool, interval: str, zero_ok: bool, one_ok: bool
) -> None:
    """NaN is rejected in every interval mode with the mode-specific message."""
    with pytest.raises(ValueError, match=rf"x must be in {interval}\. nan was passed\."):
        _check_in_zero_one(math.nan, "x", include_zero=include_zero, include_one=include_one)


@pytest.mark.ci
@pytest.mark.parametrize(("include_zero", "include_one", "interval", "zero_ok", "one_ok"), _ZERO_ONE_MODES)
def test_check_in_zero_one_boundaries(
    include_zero: bool, include_one: bool, interval: str, zero_ok: bool, one_ok: bool
) -> None:
    """The boundaries 0.0 and 1.0 are accepted or rejected according to the interval mode."""
    _check_in_zero_one(0.5, "x", include_zero=include_zero, include_one=include_one)
    for value, ok in [(0.0, zero_ok), (1.0, one_ok)]:
        if ok:
            _check_in_zero_one(value, "x", include_zero=include_zero, include_one=include_one)
        else:
            with pytest.raises(ValueError, match=rf"x must be in {interval}\. {value} was passed\."):
                _check_in_zero_one(value, "x", include_zero=include_zero, include_one=include_one)


@pytest.mark.ci
@pytest.mark.parametrize("finite", [True, False])
def test_check_float_rejects_nan(finite: bool) -> None:
    """NaN is rejected regardless of the finite flag."""
    with pytest.raises(ValueError, match=r"x must not be NaN\. nan was passed\."):
        _check_float(math.nan, "x", finite=finite)


@pytest.mark.ci
@pytest.mark.parametrize("value", [math.inf, -math.inf])
def test_check_float_infinity(value: float) -> None:
    """Infinity is rejected by default and accepted with finite=False."""
    with pytest.raises(ValueError, match=rf"x must be finite\. {value} was passed\."):
        _check_float(value, "x")
    _check_float(value, "x", finite=False)


@pytest.mark.ci
def test_check_trimming_rejects_nan() -> None:
    """A NaN trimming threshold is rejected."""
    with pytest.raises(ValueError, match=r"Invalid trimming_threshold nan\."):
        _check_trimming("truncate", math.nan)
