"""Machinery fixture, not RDK coefficients: design values that exercise every code path of ``rdk/predictive.py``.

None of these numbers is a published coefficient, bound, moment or correlation of Rezaeian and Der Kiureghian; they were
chosen only so that every marginal family, the logarithmic and linear predictor forms and a non-trivial correlation
matrix are present. The column order is ``eqhazard.stochastic.rdk.predictive.COLUMNS``.
"""

import numpy as np

# family codes: 0 lognormal, 1 beta, 2 gamma, 3 two-sided truncated exponential
_ROWS = [
    # beta0..4,               tau, sigma, fam, lo,  hi,  mean, std, rn, rp, amp, mref, rref, vref, log
    ([-1.5, 0.1, 2.0, -1.0, -0.3], 0.30, 0.50, 0, 0.0, 0.0, 0.07, 0.12, 0, 0, 0, 6.5, 20.0, 600.0, 1),
    ([-4.0, -0.5, 5.0, 0.2, -0.4], 0.40, 0.60, 1, 4.0, 40.0, 15.0, 8.0, 0, 0, 0, 6.5, 20.0, 600.0, 0),
    ([-3.0, -0.2, 3.0, 0.3, -0.1], 0.50, 0.40, 1, 0.4, 36.0, 11.0, 7.0, 0, 0, 0, 6.5, 20.0, 600.0, 0),
    ([2.0, -0.1, -1.5, -0.2, 0.0], 0.60, 0.70, 2, 0.0, 0.0, 6.0, 3.0, 0, 0, 0, 6.5, 20.0, 600.0, 0),
    ([-2.0, 0.0, 2.0, 0.1, -0.1], 0.10, 0.90, 3, -1.5, 0.6, 0.0, 0.0, 5.0, 14.0, 4.0, 6.5, 20.0, 600.0, 0),
    ([-0.3, -0.4, 0.9, -0.3, 0.2], 0.30, 0.70, 1, 0.03, 0.95, 0.2, 0.12, 0, 0, 0, 6.5, 20.0, 600.0, 0),
]
CORR = np.array(
    [
        [1.0, -0.3, 0.1, -0.2, 0.15, 0.0],
        [-0.3, 1.0, 0.6, -0.1, -0.15, -0.2],
        [0.1, 0.6, 1.0, -0.25, -0.2, -0.2],
        [-0.2, -0.1, -0.25, 1.0, -0.2, 0.25],
        [0.15, -0.15, -0.2, -0.2, 1.0, 0.0],
        [0.0, -0.2, -0.2, 0.25, 0.0, 1.0],
    ]
)


def fixture_array() -> np.ndarray:
    """Return the ``(6, 25)`` machinery-fixture array in the column order of ``predictive.COLUMNS``."""
    rows = []
    for i, (beta, tau, sigma, fam, lo, hi, mean, std, rn, rp, amp, mref, rref, vref, log) in enumerate(_ROWS):
        rows.append([*beta, tau, sigma, fam, lo, hi, mean, std, rn, rp, amp, mref, rref, vref, log, *CORR[i]])
    return np.array(rows, float)
