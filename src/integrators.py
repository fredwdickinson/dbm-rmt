import numpy as np
from numba import njit, prange
from src.forces import potential_ints, evaluate_force, coulomb_interaction, log_repulsion
from src.newton import solve_newton_single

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

@njit(parallel = True)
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
    for m in prange(M):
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
        alphas[m] = min(1.0, np.exp(log_alpha))

        if (np.log(np.random.random()) < log_alpha):
            next_x[m] = proposed
            total_accepts += 1

    return next_x, np.mean(alphas), total_accepts/M, total_crossing_rejects/M


# ==================================================
# ==================================================
# ==================================================

@njit
def raise_newton_error(status):
    """
    Raises the Newton error from a status array, outside the prange loop.
    Status: 0 converged, 1 max Newton iterations reached, 2 minimum backtracking alpha reached.
    """
    if (np.any(status == 1)):
        raise ValueError("Reached maximum number of Newton iterations.")
    
    if (np.any(status == 2)):
        raise ValueError("Minimum alpha reached in backtracking Newton step.")

"""
IMLA code taken from the dissertation, but uses an exact solver for the inverse Hessian instead of CG.
Refactored to remove some diagnostic parts.
"""

@njit(parallel = True)
def implicit_newton_step(x, dt, potential_int, beta, newton_tol = 1e-9, noise = None):
    """ 
    Performs the implicit step with Newton's method with an exact inverse Hessian solve.
    Not optimised because it does not store Coulomb/Hessian information.
    Removed diagnostic tracking.
    Inputs:
        x (ndarray): current state.
        dt (float): step size.
        potential_int (int): maps to the potential, e.g. 0 for quadratic.
        beta (float): beta.
        newton_tol (float): default 1e-9, tolerance for Newton solve.
    """

    M, N = x.shape 
    next_x = np.copy(x)
    max_newton_iters = max(20, int(N/20)) # e.g. at N = 1000 max is 50, conservative.

    # Add in tracking information later, if wanted.
    # newton_iters = np.zeros(M)

    # Noise, included in the solve.
    noise_scale = np.sqrt(2*dt/(beta*N))
    if (noise is None):
        noise = np.random.normal(0.0, 1.0, x.shape)

    z = x + noise_scale*noise 
    status = np.zeros(M, dtype = np.int64) # Newton status per realisation, errors raised after the loop.

    for m in prange(M):
        # Constructs the Coulomb and Hessian in same loop.
        next_state, status[m] = solve_newton_single(
            x[m], z[m], dt, potential_int, max_newton_iters, newton_tol)

        next_x[m] = next_state

    raise_newton_error(status)
    return next_x

@njit(parallel = True)
def imla_newton_step(x, dt, potential_int, beta, newton_tol = 1e-9, noise = None):
    """
    IMLA step, reusing the ILA Newton solver. See the proximal operator equivalence.
    """

    M, N = x.shape
    next_x = np.zeros_like(x); z_mid = np.zeros_like(x);
    max_newton_iters = max(50, int(N/20))

    # Also add in tracking information later, if wanted.
    # newton_iters = np.zeros(M)

    # Same noise draw as ILA, target only takes half.
    noise_scale = np.sqrt(2*dt/(beta*N))
    if (noise is None):
        noise = np.random.normal(0.0, 1.0, x.shape)

    w = x + 0.5*noise_scale*noise # Called z in ILA.
    dt_mid = 0.5*dt 
    status = np.zeros(M, dtype = np.int64) # Newton status per realisation, errors raised after the loop.

    for m in prange(M):
        current_z, status[m] = solve_newton_single(
            x[m], w[m], dt_mid, potential_int, max_newton_iters, newton_tol)

        next_x[m] = 2.0*current_z - x[m] # 2prox - current. Here is where potential cross.
        z_mid[m] = current_z # Solution to the proximal part.
        # newton_iters[m] = trial_newton_iters

    raise_newton_error(status)
    return next_x, z_mid

# ==================================================
# ==================================================
# ==================================================

""" 
MAIMLA code from the dissertation, with added
    - maimla_log_alpha() function to calculate the Metropolis info.
    - maimla_proposal_info() function to calculate info for scaling argument.
"""

@njit
def maimla_log_alpha(x, y, u, potential_int, beta):
    """
    Log acceptance ratio for one MAIMLA proposal. Assumes proposal is ordered
    (crossings are handled in the step).

    Parameters:
        x (ndarray): current state, shape (N, ).
        y (ndarray): proposed state, shape (N, ).
        u (ndarray): proximal part, the midpoint (x + y)/2, shape (N, ).
        potential_int (int): maps to the potential, e.g. 0 for quadratic.
        beta (float): beta.
    """

    N = x.shape[0]

    # Metropolis logic. V: x, y; log rep: x, y; V': u; Coulomb: u.
    v_x = evaluate_force(x, potential_int, 0); v_y = evaluate_force(y, potential_int, 0)
    v_prime_u = evaluate_force(u, potential_int, 1)
    log_rep_x = log_repulsion(x); log_rep_y = log_repulsion(y)
    coulomb_u = coulomb_interaction(u)
    grad_H_u = 1/2*v_prime_u - 1/N*coulomb_u

    sum_H_x = 1/2*np.sum(v_x) - 1/N*log_rep_x
    sum_H_y = 1/2*np.sum(v_y) - 1/N*log_rep_y
    log_pi_ratio = -beta*N*(sum_H_y - sum_H_x)

    # See notes for how it cancels as below.
    log_q_ratio = -beta*N*np.sum((x - y)*grad_H_u)

    return log_pi_ratio + log_q_ratio

@njit(parallel = True)
def maimla_newton_step(prev_x, dt, potential_int, beta, newton_tol = 1e-9, noise = None):
    """
    MAIMLA step.
    """

    M, N = prev_x.shape
    total_accepts = 0;  total_crossing_rejects = 0 
    alphas = np.zeros(M, dtype = np.float64) # Acceptance rates.
    next_x = np.copy(prev_x)

    # IMLA proposal.
    proposed_x, z_mid = imla_newton_step(prev_x, dt, potential_int, beta, newton_tol, noise)

    for m in prange(M):
        x = prev_x[m]; y = proposed_x[m]
        u = z_mid[m] # Proximal part is the midpoint? Want to check this.

        # Check for crossings, reject if true.
        crossing = False 
        for j in range(N - 1):
            if (y[j] >= y[j + 1]):
                crossing = True 
                break 
        
        if (crossing):
            total_crossing_rejects += 1
            continue 
        
        log_alpha = maimla_log_alpha(x, y, u, potential_int, beta)
        alphas[m] = min(1.0, np.exp(log_alpha))

        if (np.log(np.random.random()) < log_alpha):
            next_x[m] = y 
            total_accepts += 1
    
    return next_x, np.mean(alphas), total_accepts/M, total_crossing_rejects/M

@njit(parallel = True)
def maimla_proposal_info(x, dt, potential_int, beta, noise, newton_tol = 1e-9):
    """
    Returns per-realisation info instead of averages.

    Parameters:
        x (ndarray): current state, shape (M, N), e.g. an exact sample from the tridiagonal model.
        dt (float): step size.
        potential_int (int): maps to the potential, e.g. 0 for quadratic.
        beta (float): beta.
        noise (ndarray): standard normal noise, shape (M, N).
        newton_tol (float): default 1e-9, tolerance for Newton solve.
    """

    M, N = x.shape
    delta = np.full(M, np.inf) # -log_alpha, infinity if crossed.
    crossed = np.zeros(M, dtype = np.bool_) # true/false.
    alphas = np.zeros(M, dtype = np.float64) # acceptance probability min(1, exp(-Delta).
    sq_jump = np.zeros(M, dtype = np.float64) # squared jump.

    # IMLA proposal, same as in maimla_newton_step.
    proposed_x, z_mid = imla_newton_step(x, dt, potential_int, beta, newton_tol, noise)

    for m in prange(M):
        current = x[m]; y = proposed_x[m]
        sq_jump[m] = np.sum((y - current)**2)

        # Crossing means rejection, leave delta=inf and alpha=0.
        if (not check_ordered(y)):
            crossed[m] = True
            continue

        log_alpha = maimla_log_alpha(current, y, z_mid[m], potential_int, beta)
        delta[m] = -log_alpha
        alphas[m] = min(1.0, np.exp(log_alpha))

    return delta, crossed, alphas, sq_jump