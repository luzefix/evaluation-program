"""Covariance of least-squares fits."""

from __future__ import annotations

import numpy as np


def inv_normal(jac) -> np.ndarray:
    """(J^T J)^-1 for the covariance of a fit whose parameters differ by many orders of magnitude.

    A pseudo-inverse of J^T J itself drops the parameters with small derivatives (a time constant of
    600 s next to an amplitude of 1e-6 V) and gives them the error 0. So every column is brought to
    length 1 first. Parameters that the data cannot tell apart get large errors; one without any
    influence (column of zeros) keeps 0: 'not determined'."""
    J = np.asarray(jac, float)
    n = np.sqrt(np.sum(J * J, axis=0))
    out = np.zeros((n.size, n.size))
    use = np.flatnonzero(n > 0)
    if not use.size:
        return out
    Q = J[:, use] / n[use]
    M = Q.T @ Q
    try:
        C = np.linalg.inv(M)
        if not np.isfinite(C).all() or (np.diag(C) < 0).any():
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        C = np.linalg.pinv(M)
    out[np.ix_(use, use)] = C / np.outer(n[use], n[use])
    return out
