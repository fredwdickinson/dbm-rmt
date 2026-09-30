from src.random_matrix import tridiagonal_beta_hermite 
from src.integrators import maimla_newton_step, mala_step
import numpy as np

def find_constant(method, M, N_init, dt_power, beta, target_accept, 
                  K_init = None, tol = 0.005, search_tol = 1e-6):
    """ 
    Find the constant K for the step size scaling so that at N = `N_init`, with dt = N^`dt_power`,
    the acceptance probability is `target_accept`. 
    Parameters:
        method (str): method (maimla or mala).
        M (int): number of independent trials.
        N_init (int): target dimension.
        dt_power (float): exponent of step size regime.
        beta (float) beta.
        target_accept (float): target acceptance rate.
        K_init (float): upper bound for binary search on constant.
        tol (float): tolerance of acceptance rate to target (absolute).
    """

    method = method.lower()
    if (method not in ["mala", "maimla"]):
        raise ValueError("Not supported method: ", method)

    if (K_init is None):
        K_init = 1000 # Very conservative upper bound.

    K_low = 0.0; K_high = K_init
    constant_found = False
    iters = 0

    # Binary search.
    while (not constant_found):
        iters += 1

        # Exact sample from tridiagonal.
        exact_sample = tridiagonal_beta_hermite(M, N_init, beta, normalised = True)

        K = K_low + (K_high - K_low)/2
        dt =  K*N_init**dt_power # K*N**power, K is mid of current range.

        if (method == "maimla"):
            # Average of the alphas, not actual acceptance rate.
            _, avg_accept, _, _ = maimla_newton_step(exact_sample, dt, potential_int = 0, beta = beta)
        else:
            _, avg_accept, _, _ = mala_step(exact_sample, dt, potential_int = 0, beta = beta) 

        # For debugging/insight into how to choose K_init.
        # print(f"[{N_init}, {dt_power}] K = {K}, average accept = {avg_accept:.4f}.")

        if (np.abs(target_accept - avg_accept) < tol):
            return K, iters 
        
        elif ((K_high - K_low)/K_high < search_tol):
            raise ValueError("Maxmimum iterations exceeded.")
        elif (target_accept - avg_accept > 0):
            # Acceptance rate too low, decrease K.
            K_high = K 
        elif (target_accept - avg_accept < 0):
            # Acceptance rate too high, increase K.
            K_low = K

def one_step_scaling(method, M, N_range, dt_powers, dt_constants, beta):
    """
    Runs one step of MALA from an exact sample for various step size regimes.
    Parameters:
        method (str): method of choice (mala or maimla).
        M (int): number of independent trials.
        N_range (list): list of dimenions N.
        dt_powers (list): list step size exponents, i.e. the power x s.t. dt = K*N^x. 
        dt_constants (list): list of step size constants, i.e. the constant K s.t. dt = K*N^x.
        beta (float): beta.
    """

    method = method.lower()
    if (method not in ["mala", "maimla"]):
        raise ValueError("Not supported method: ", method)

    # Shape (num_powers, num_dimensions).
    accepts = np.zeros((len(dt_powers), len(N_range)), dtype = np.float64)

    for i, (K, dt_power) in enumerate(zip(dt_constants, dt_powers)):
        for j, N in enumerate(N_range):
            # K*N**pow.
            dt = K*N**dt_power
            exact_sample = tridiagonal_beta_hermite(M, N, beta, normalised = True)

            if (method == "maimla"):
                # Average of the alphas, not actual acceptance rate.
                _, avg_acceptance, _, _ = maimla_newton_step(exact_sample, dt, potential_int = 0, beta = beta)
            else:
                _, avg_acceptance, _, _ = mala_step(exact_sample, dt, potential_int = 0, beta = beta)

            accepts[i, j] = avg_acceptance

    return accepts

# ==================================================
# ==================================================
# ==================================================

def long_chain_scaling(method, M, N_range, dt_constants, beta):
    """ 
    
    """
