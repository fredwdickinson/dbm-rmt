import numpy as np
from scipy.linalg import eigh_tridiagonal
from numba import njit

"""
Code for classical ideas in RMT, i.e. direct construction of the Gaussian ensembles, the tridiagonal model,
known limiting laws and approximations (semicircle law, Wigner's surmise).
Not decorated with @njit.
"""

def gaussian_ensemble(M, N, sigma2 = None, invariance = "unitary"):
    """ 
    Returns the eigenvalues of a random matrix from the GOE, GUE, or GSE.
    Scaling sigma2 = 1/N gives support [-2, 2].
    Parameters:
        N (int): matrix dimension
        sigma2 (float): entrywise variance.
        invariance (str): orthogonal, unitary, or symplectic.
    """

    if (invariance not in ["orthogonal", "unitary", "symplectic"]):
        raise ValueError("Unsupported invariance type for the Gaussian ensembles.")

    if (sigma2 is None):
        sigma2 = 1/N # Assume scaling on [-2, 2].

    sigma = np.sqrt(sigma2)
    if (invariance == "orthogonal"):
        X = np.random.normal(0, sigma, (M, N, N))
        mat = (X + X.transpose(0, 2, 1))/np.sqrt(2.0)

    elif (invariance == "unitary"):
        X = np.random.normal(0, sigma, (M, N, N)) + 1j*np.random.normal(0, sigma, (M, N, N))
        mat = (X + X.conj().transpose(0, 2, 1))/2.0 

    else:
        raise NotImplementedError()

    return np.linalg.eigvalsh(mat) # Shape (M, N).

def tridiagonal_beta_hermite(M, N, beta, normalised = False):
    """ 
    Builds and solves the eigenvalues for the tridiagonal beta-hermite random matrix.
    Parameters:
        M (int): number of independent trials.
        N (int): matrix dimension, square.
        beta (float): positive.
    """

    # Gaussian (0, 2).
    diags = np.random.normal(0.0, np.sqrt(2.0), size = (M, N))

    # Off diagonals are chi with (N-1)*beta degrees of freedom.
    dof = beta*(N - 1 - np.arange(N - 1)) # e.g. N = 10, beta = 2, gives 18, 16, 14, ..., 2.
    off_diags = np.sqrt(np.random.chisquare(dof, size = (M, N - 1)))

    # Apply 1/sqrt(2) scaling and use SciPy's tridiagonal solver.
    eigenvalues = np.empty((M, N), dtype = np.float64)
    for m in range(M):
        eigenvalues[m] = eigh_tridiagonal(diags[m]/np.sqrt(2.0), off_diags[m]/np.sqrt(2.0), eigvals_only = True)

    if (normalised):
        return np.sqrt(2/(beta*N))*eigenvalues # Concentrate on [-2, 2]
    else:
        return eigenvalues # Concentrate on [-\sqrt(2beta*N), \sqrt(2beta*N)].

# ==================================================
# ==================================================
# ==================================================

def semicircle_density(s, R = 2.0):
    # Radius R, either 2 or np.sqrt(2*beta*N).
    condition = np.abs(s) <= R 
    density = np.zeros_like(s, dtype = np.float64)

    density[condition] = 2/(np.pi*(R**2))*np.sqrt((R**2) - (s[condition]**2))
    return density

def semicircle_cdf(s, R = 2.0):
    # Radius R, either 2 or np.sqrt(2*beta*N).
    left = s <= -R; right = s >= R; mid = (s > -R) & (s < R)
    cdf = np.empty_like(s, dtype = np.float64)

    cdf[left] = 0.0; cdf[right] = 1.0
    cdf[mid] = 1/2 + (s[mid]*np.sqrt(R**2 - s[mid]**2))/(np.pi*R**2) + np.arcsin(s[mid]/R)/np.pi
    
    return cdf

def quartic_density(q, g, s = None, resolution = 5000):
    # For now assuming the pure case q = 0.0,
    # can extend to more general qx^2/2 + gx^4/4.

    if (q != 0.0):
        raise NotImplementedError(r"Assume quartic density is pure case only ($q = 0.0$).")
        # a = np.sqrt((np.sqrt(1 + 12*g) - 1)/(6*g))
        # 1/(2*np.pi)*(1 + 2*g*(a**2) + g*(s[condition]**2))*np.sqrt(4*(a**2) - s[condition]**2)

    a = (3.0*g)**(-1/4); R = 2*a
    if (s is None):
        s = np.linspace(-R, R, resolution)

    condition = np.abs(s) <= R 
    density = np.zeros_like(s, dtype = np.float64)

    density[condition] = 1/(2*np.pi)*(2*g*(a**2) + g*(s[condition]**2))*np.sqrt(4*(a**2) - s[condition]**2)
    return s, density

# ==================================================

def wigner_surmise(s, beta):
    match beta:
        case 1:
            a = np.pi/2; b = np.pi/4;
        case 2:
            a = 32/(np.pi**2); b = 4/np.pi;
        case 4:
            a = 262144/(729*np.pi**3); b = 64/(9*np.pi);
        case _:
            raise NotImplementedError("Not implemented general beta for Wigner surmise.")

    return a*(s**beta)*np.exp(-b*s**2)

