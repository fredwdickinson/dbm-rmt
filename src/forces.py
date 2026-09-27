import numpy as np
from numba import njit, prange

""" 
Handles the forces, i.e. all the potentials, the Coulomb interaction, the log repulsion, ... 
Needs Numba compilation because its called by the integrators.
"""

# Removed quad-quartic, just focus on quadratic and quartic.
potential_ints = {"quadratic": 0, "quartic": 1}

@njit
def evaluate_force(x, potential_int, deriv_int):
    """ 
    Evaluate V, V', V'' for supported potentials.
    Parameters:
        x (ndarray): eigenvalues.
        potential_int (int): supported potential int.
        deriv_int (int): derivative (0, 1, 2).
    """

    key = 10*potential_int + deriv_int 
    match key:
        case 0:
            return V_quadratic(x)
        case 1:
            return V_prime_quadratic(x)
        case 2:
            return V_double_prime_quadratic(x)

        case 10:
            return V_quartic(x)
        case 11:
            return V_prime_quartic(x)
        case 12:
            return V_double_prime_quartic(x)

        case _:
            raise NotImplementedError()

# ==================================================
# ==================================================
# ==================================================

@njit
def coulomb_interaction(x):
    """ 
    Evaluates the sum of pairwise interactions. Returns (N, )
    Does not apply the mean-field scaling here (does not div by N).
    Parameters:
        x (ndarray): eigenvalues, shape MxN.
    """

    if (x.ndim == 1):
        N = x.shape[0]
        coulomb = np.zeros(N, dtype = np.float64)

        for i in range(N):
            for j in range(N):
                if (i != j):
                    coulomb[i] += 1.0/(x[i] - x[j])

        return coulomb
    
    elif (x.ndim == 2):
        return coulomb_interaction_batch(x)
    else:
        raise ValueError("Unsupported particle shape.")

@njit(parallel = True)
def coulomb_interaction_batch(x):
    """
    Batch (M, N) version of coulomb_interaction, parallel.
    """ 

    M, N = x.shape
    coulomb = np.zeros((M, N), dtype = np.float64)

    for m in prange(M):
        for i in range(N):
            for j in range(N):
                if (i != j):
                    coulomb[m, i] += 1.0/(x[m, i] - x[m, j])

    return coulomb

@njit
def log_repulsion(x):
    """
    Evaluates the sum of the log repulsion interaction for particles,
    particle shape (N, ) or (M, N). Returns scalar.
    """

    if (x.ndim == 1):
        N = x.shape[0]
        log_repulsion = 0.0
        for i in range(N):
            for j in range(i + 1, N):
                log_repulsion += np.log(np.abs(x[i] - x[j]))

        return log_repulsion 
    else:
        raise NotImplementedError()

@njit
def V_quadratic(x):
    return x**2/2 

@njit
def V_prime_quadratic(x):
    return x 

@njit
def V_double_prime_quadratic(x):
    return np.ones_like(x)

@njit
def V_quartic(x):
    return x**4/4

@njit
def V_prime_quartic(x):
    return x**3 

@njit
def V_double_prime_quartic(x):
    return 3*x**2