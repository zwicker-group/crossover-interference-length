"""Tests for coefficient of coincidence (CoC) curve calculations.

Compares Python and JavaScript implementations of three different CoC algorithms:
1. mwhite - Based on MADpatterns implementation
2. total_average - Total average approach
3. mernst - According to Marcel Ernst (2023)

.. note::
   The mwhite implementations in Python and JavaScript use different algorithms:
   - JavaScript: calculates individual pair ratios then averages them
   - Python: calculates aggregate observed and expected frequencies then divides
   This leads to different results (up to ~60% difference). Tests use higher tolerance.

.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import numpy as np
import pytest
from conftest import call_javascript
from test_interference_length import format_positions_for_python, scale_positions

from measure_CO_interference import (
    coefficient_of_coincidence_mernst,
    coefficient_of_coincidence_mwhite,
    coefficient_of_coincidence_total_average,
    init_parameters,
)


def compare_coc_implementations(
    positions_normalized,
    length,
    coc_method,
    expected_tolerance=0.01,
    num_intervals=15,
    pad_positions=False,
):
    """Compare Python and JavaScript coefficient of coincidence implementations.

    :param positions_normalized: List of lists with positions in [0, 1] range
    :param length: Chromosome length
    :param coc_method: CoC method to use ('mwhite', 'total_average', or 'mernst')
    :param expected_tolerance: Relative tolerance for comparison (default 1%)
    :param num_intervals: Number of intervals for CoC calculation (default 15)
    :param pad_positions: If True, pad positions with NaN; if False, convert directly
    :return: Tuple (js_coc_x, js_coc_y, py_coc_x, py_coc_y) for further inspection
    """
    # Scale positions to physical units
    positions = scale_positions(positions_normalized, length)

    # Call JavaScript
    js_method = coc_method  # Method names should match between Python and JS
    js_func_name = f"calcCoC{js_method.replace('_', ' ').title().replace(' ', '')}"
    js_result = call_javascript(js_func_name, positions, length, num_intervals)
    # Convert None (from JSON null) to NaN
    js_coc_x = np.array(
        [float(x) if x is not None else np.nan for x in js_result["coc_x"]]
    )
    js_coc_y = np.array(
        [float(y) if y is not None else np.nan for y in js_result["coc_y"]]
    )

    # Format positions for Python
    if pad_positions:
        py_positions = format_positions_for_python(positions_normalized)
    else:
        py_positions = np.array(positions_normalized, dtype=float)

    # Calculate CoC in Python
    parameters = init_parameters(
        {
            "length": length,
            "NUM_INTERVALS": num_intervals,
            "COC_IMPLEMENTATION": coc_method,
        }
    )

    if coc_method == "mwhite":
        py_coc_x, py_coc_y = coefficient_of_coincidence_mwhite(py_positions, parameters)
    elif coc_method == "total_average":
        py_coc_x, py_coc_y = coefficient_of_coincidence_total_average(
            py_positions, parameters
        )
    elif coc_method == "mernst":
        py_coc_x, py_coc_y = coefficient_of_coincidence_mernst(py_positions, parameters)
    else:
        raise ValueError(f"Unknown CoC method: {coc_method}")

    if len(py_coc_x) == len(js_coc_x) + 1:
        # Some Python code includes the first point, which is not returned in javascript
        py_coc_x, py_coc_y = py_coc_x[1:], py_coc_y[1:]
    assert len(js_coc_y) == len(py_coc_y)

    # Compare results
    if coc_method == "mernst":
        x_expect = np.linspace(0, length, len(js_coc_x) + 1)
        x_expect = 0.5 * (x_expect[1:] + x_expect[:-1])
    else:
        x_expect = np.linspace(0, length, len(js_coc_x) + 2)[1:-1]
    np.testing.assert_allclose(js_coc_x, x_expect)
    np.testing.assert_allclose(py_coc_x, x_expect)
    np.testing.assert_allclose(js_coc_y, py_coc_y, rtol=expected_tolerance)
    return js_coc_x, js_coc_y, py_coc_x, py_coc_y


@pytest.mark.parametrize("method", ["mwhite", "total_average"])
def test_coc_simple_two_crossovers(method):
    """Test CoC with simple data: 4 samples with 2 crossovers each."""
    positions_normalized = [[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6]]
    length = 15.0
    compare_coc_implementations(positions_normalized, length, method)


@pytest.mark.parametrize("method", ["mwhite", "total_average"])
def test_coc_many_samples(method):
    """Test CoC with many samples."""
    positions_normalized = [[i * 0.01, (i + 0.5) * 0.01] for i in range(50)]
    length = 20.0
    compare_coc_implementations(positions_normalized, length, method)


@pytest.mark.parametrize("method", ["mwhite", "total_average"])
def test_coc_varying_crossovers(method):
    """Test CoC with varying number of crossovers per sample."""
    positions_normalized = [
        [0.1, 0.9],
        [0.2, 0.5, 0.8],
        [0.3, 0.6],
        [0.1, 0.4, 0.7, 0.9],
    ]
    length = 10.0
    compare_coc_implementations(
        positions_normalized,
        length,
        method,
        pad_positions=True,
        expected_tolerance=0.10,
    )


@pytest.mark.parametrize("method", ["mwhite", "total_average"])
def test_coc_duplicate_positions(method):
    """Test CoC with duplicate positions across samples."""
    positions_normalized = [
        [0.5, 0.2],
        [0.5, 0.8],
        [0.5, 0.3],
        [0.5, 0.7],
        [0.5, 0.4],
        [0.5, 0.6],
    ]
    length = 10.0
    compare_coc_implementations(positions_normalized, length, method)


@pytest.mark.parametrize("method", ["mwhite", "total_average"])
@pytest.mark.parametrize("num_intervals", [5, 10, 20])
def test_coc_different_intervals(method, num_intervals):
    """Test CoC with different number of intervals."""
    positions_normalized = [[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6]]
    length = 15.0
    compare_coc_implementations(
        positions_normalized, length, method, num_intervals=num_intervals
    )


@pytest.mark.parametrize("method", ["mwhite", "total_average", "mernst"])
@pytest.mark.parametrize("shape", [(2, 10), (10, 2)])
def test_coc_random(method, shape):
    """Test CoC with many samples."""
    positions_normalized = np.random.uniform(size=shape)
    length = 20.0
    compare_coc_implementations(positions_normalized, length, method)


# Tests for mernst implementation
# @pytest.mark.skip(reason="mernst implementations use different algorithms")
def test_coc_mernst_simple_two_crossovers():
    """Test mernst CoC with simple data: 4 samples with 2 crossovers each."""
    positions_normalized = [[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6]]
    length = 15.0
    compare_coc_implementations(positions_normalized, length, "mernst")


# @pytest.mark.skip(reason="mernst implementations use different algorithms")
def test_coc_mernst_many_samples():
    """Test mernst CoC with many samples."""
    positions_normalized = [[i * 0.01, (i + 0.5) * 0.01] for i in range(50)]
    length = 20.0
    compare_coc_implementations(positions_normalized, length, "mernst")


# @pytest.mark.skip(reason="mernst implementations use different algorithms")
def test_coc_mernst_varying_crossovers():
    """Test mernst CoC with varying number of crossovers per sample."""
    positions_normalized = [
        [0.1, 0.9],
        [0.2, 0.5, 0.8],
        [0.3, 0.6],
        [0.1, 0.4, 0.7, 0.9],
    ]
    length = 10.0
    compare_coc_implementations(
        positions_normalized,
        length,
        "mernst",
        pad_positions=True,
        expected_tolerance=0.10,
    )


# @pytest.mark.skip(reason="mernst implementations use different algorithms")
def test_coc_mernst_duplicate_positions():
    """Test mernst CoC with duplicate positions across samples."""
    positions_normalized = [
        [0.5, 0.2],
        [0.5, 0.8],
        [0.5, 0.3],
        [0.5, 0.7],
        [0.5, 0.4],
        [0.5, 0.6],
    ]
    length = 10.0
    compare_coc_implementations(positions_normalized, length, "mernst")


# @pytest.mark.skip(reason="mernst implementations use different algorithms")
@pytest.mark.parametrize("num_intervals", [5, 10, 20])
def test_coc_mernst_different_intervals(num_intervals):
    """Test mernst CoC with different number of intervals."""
    positions_normalized = [[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6]]
    length = 15.0
    compare_coc_implementations(
        positions_normalized, length, "mernst", num_intervals=num_intervals
    )


# Cross-method comparison tests
@pytest.mark.skip(reason="mwhite has algorithmic differences")
def test_coc_methods_produce_similar_results():
    """Test that all three CoC methods produce qualitatively similar results on the same data.

    While the exact values may differ (each method has a different approach),
    the overall trend should be similar.
    """
    positions_normalized = [[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6]]
    length = 15.0

    _js_mwhite_x, _js_mwhite_y, py_mwhite_x, py_mwhite_y = compare_coc_implementations(
        positions_normalized, length, "mwhite"
    )
    _js_total_x, _js_total_y, py_total_x, py_total_y = compare_coc_implementations(
        positions_normalized, length, "total_average"
    )
    _js_mernst_x, _js_mernst_y, py_mernst_x, py_mernst_y = compare_coc_implementations(
        positions_normalized, length, "mernst"
    )

    # All methods should return arrays of the same length (number of intervals)
    assert len(py_mwhite_y) == len(py_total_y) == len(py_mernst_y), (
        f"CoC curve lengths differ: mwhite={len(py_mwhite_y)}, "
        f"total_average={len(py_total_y)}, mernst={len(py_mernst_y)}"
    )

    # Verify that the x-axis values are reasonable
    for x_vals in [py_mwhite_x, py_total_x, py_mernst_x]:
        assert np.all(x_vals >= 0), "CoC x-axis should be non-negative"
        assert np.all(x_vals <= length), (
            "CoC x-axis should not exceed chromosome length"
        )
