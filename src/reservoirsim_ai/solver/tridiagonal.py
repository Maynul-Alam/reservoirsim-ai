"""Tridiagonal matrix solver using Thomas algorithm."""

import numpy as np
from typing import Tuple


def thomas_solver(
    lower: np.ndarray,
    main: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray
) -> np.ndarray:
    """
    Solve tridiagonal system Ax = d using Thomas algorithm.
    
    Parameters
    ----------
    lower : np.ndarray
        Lower diagonal (size n-1), l[1] to l[n-1]
    main : np.ndarray
        Main diagonal (size n)
    upper : np.ndarray
        Upper diagonal (size n-1), u[0] to u[n-2]
    rhs : np.ndarray
        Right-hand side (size n)
    
    Returns
    -------
    x : np.ndarray
        Solution vector (size n)
    
    Notes
    -----
    The system is:
        main[0]*x[0] + upper[0]*x[1] = rhs[0]
        lower[0]*x[0] + main[1]*x[1] + upper[1]*x[2] = rhs[1]
        ...
        lower[n-2]*x[n-2] + main[n-1]*x[n-1] = rhs[n-1]
    """
    n = len(main)
    
    # Validate dimensions
    if len(rhs) != n:
        raise ValueError("RHS length must match main diagonal length")
    if len(lower) != n - 1:
        raise ValueError("Lower diagonal must have length n-1")
    if len(upper) != n - 1:
        raise ValueError("Upper diagonal must have length n-1")
    
    # Handle trivial case (n=1)
    if n == 1:
        if main[0] == 0:
            raise ValueError("Zero main diagonal for n=1")
        return np.array([rhs[0] / main[0]])
    
    # Copy arrays to avoid modifying originals
    # We'll create c and d as arrays of size n for easier indexing
    c = np.zeros(n)
    d = np.zeros(n)
    c[:n-1] = upper.copy()
    d[:] = rhs.copy()
    a = lower.copy()
    b = main.copy()
    
    # Forward sweep
    # Compute c_prime[0] and d_prime[0]
    if b[0] == 0:
        raise ValueError("Zero main diagonal at index 0")
    c[0] = c[0] / b[0]
    d[0] = d[0] / b[0]
    
    for i in range(1, n):
        denom = b[i] - a[i-1] * c[i-1]
        if denom == 0:
            raise ValueError(f"Zero denominator at index {i}")
        m = 1.0 / denom
        # Only update c[i] if i < n-1 (since c[n-1] is unused)
        if i < n - 1:
            c[i] = c[i] * m
        d[i] = (d[i] - a[i-1] * d[i-1]) * m
    
    # Backward substitution
    x = np.zeros(n)
    x[-1] = d[-1]
    for i in range(n-2, -1, -1):
        x[i] = d[i] - c[i] * x[i+1]
    
    return x