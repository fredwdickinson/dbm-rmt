import numpy as np
from numba import njit
from src.forces import potential_ints, evaluate_force, coulomb_interaction, log_repulsion

"""
One-step schemes for simulating DBM.
Uses Numba (see https://numba.readthedocs.io/en/stable/user/5minguide.html).
"""

@njit 
def check_ordered(x):
    """ 
    Check that the current state is ordered.
    """
    N = x.shape[0]; ordered = True
    for i in range(N - 1):
        if (x[i] >= x[i + 1]):
            ordered = False 
            break 

    return ordered

@njit
def euler_step(x, dt, potential_int, beta):
    """ 
    Explicit Euler step.
    Parameters:
        x (ndarray): current state, shape (M, N).
        dt (float): step size.
        potential (int): choice of V, e.g. 0 is Gaussian.
        beta (float): beta.
    """

    M, N = x.shape
    v_prime = evaluate_force(x, potential_int, 1)
    coulomb = coulomb_interaction(x) # Sum of pairwise repulsion terms.

    return x + (1/N*coulomb - 1/2*v_prime)*dt + np.sqrt(2.0*dt/(beta*N))*np.random.normal(0, 1, x.shape)

@njit
def mala_step(x, dt, potential_int, beta):
    """
    MALA step.
    It would be more efficient to accept the Coulomb interaction as an argument to avoid recalculating every step.
    """

    M, N = x.shape # Numba check each realisation independently.
    total_accepts = 0; total_crossing_rejects = 0;
    alphas = np.zeros(M, dtype = np.float64) # Acceptance rates.
    next_x = np.copy(x); 

    # Proposal.
    v_prime_x = evaluate_force(x, potential_int, 1)
    coulomb_x = coulomb_interaction(x)
    grad_H_N_x = 1/2*v_prime_x - 1/N*coulomb_x 

    noise = np.random.normal(0, 1, x.shape)
    y = x - grad_H_N_x*dt + np.sqrt(2*dt/(beta*N))*noise # Explicit Euler

    # Check each accept/reject individually.
    for m in range(M):
        current = x[m]
        proposed = y[m]

        # First check crossings: if cross then reject.
        ordered = check_ordered(proposed)
        if (not ordered):
            next_x[m] = current
            total_crossing_rejects += 1
            continue

        # No crossing, continue with standard accept/reject.
        # Need H_N(x), H_N(y), and grad of both. Have grad for x already.
        # Start with H_N(x) and H_N(y).
        v_x = evaluate_force(current, potential_int, 0)
        v_y = evaluate_force(proposed, potential_int, 0)
        log_repulsion_x = log_repulsion(current)
        log_repulsion_y = log_repulsion(proposed)

        H_N_x = 1/2*np.sum(v_x) - 1/N*log_repulsion_x 
        H_N_y = 1/2*np.sum(v_y) - 1/N*log_repulsion_y 

        # Drift at proposed state y.
        v_prime_y = evaluate_force(proposed, potential_int, 1)
        coulomb_y = coulomb_interaction(proposed)
        grad_H_N_y = 1/2*v_prime_y - 1/N*coulomb_y 

        # Work with log acceptance, so pi diff and transition diff.
        pi_diff = -beta*N*(H_N_y - H_N_x)
        log_q_y_x = -beta*N/(4*dt)*np.sum((current - proposed + dt*grad_H_N_y)**2)
        log_q_x_y = -beta*N/(4*dt)*np.sum((proposed - current + dt*grad_H_N_x[m])**2)
        transition_diff = log_q_y_x - log_q_x_y

        log_alpha = pi_diff + transition_diff
        alphas[m] = min(1, np.exp(log_alpha))

        if (np.log(np.random.random()) < log_alpha):
            next_x[m] = proposed
            total_accepts += 1

    return next_x, np.mean(alphas), total_accepts/M, total_crossing_rejects/M