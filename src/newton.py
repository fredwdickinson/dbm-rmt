import numpy as np
from numba import njit
from src import forces

@njit
def construct_hess_coulomb(current_x, dt, v_double_prime):
    """
    Fills the Hessian and Coulomb interaction arrays in the same loop.
    Hessian is
    Input:
        current_x (ndarray): current state.
        dt (float): step size.
        v_double_prime (ndarray): array of V''(x).
    """

    N = current_x.shape[0]
    hess = np.zeros((N, N)); coulomb = np.zeros(N)

    for i in range(N):
        force_i = 0.0; diag_sum_i = 0.0;
        for j in range(N):
            if (i != j):
                diff = current_x[i] - current_x[j]
                inv_diff = 1.0/diff; inv_sq = inv_diff*inv_diff
                force_i += inv_diff

                hess[i, j] = -1.0/N*inv_sq
                diag_sum_i += inv_sq

        coulomb[i] = force_i/N
        hess[i, i] = diag_sum_i/N + 1.0/dt + 0.5*v_double_prime[i]

    return hess, coulomb

@njit
def backtracking_step_size(current_x, proposed_x, y, min_alpha = 1/256):
    """
    Finds the largest alpha = 1/2^k so that x - alpha*newton_step remains ordered.
    Returns the step update and a flag, False if the minimum alpha was reached.
    Returns a flag rather than raising, because an exception raised inside a prange loop is not
    passed back properly (the call returns normally and the error surfaces on the next Numba call).

    current_x (ndarray): current state.
    proposed_x (ndarray): empty temp array for placeholder.
    y (ndarray): Newton step direction.
    min_alpha (float): minimum step length, default 1/256.
    """

    N = current_x.shape[0]
    alpha = 1.0;
    while (alpha >= min_alpha):
        # Write the proposal into the temp array.
        for i in range(N):
            proposed_x[i] = current_x[i] - alpha*y[i]

        crossings = False # Check for crossings.
        for i in range(N - 1):
            if (proposed_x[i] >= proposed_x[i+1]):
                crossings = True
                break

        if (not crossings):
            return proposed_x, True

        alpha = 0.5*alpha # If crossings, update by 0.5.

    # Reaching here means minimum alpha reached, the caller handles the error.
    return proposed_x, False

@njit
def solve_newton_single(x_m, z_m, dt, potential_int, max_newton_iters, newton_tol):
    """
    Newton solve for one step.
    Defaults for max_newton_iters and newton_tol given in parent function.
    Inputs:
        x_m (ndarray): current state.
        z_m (ndarray): current state with noisy step.
        dt (float): step size.
        potential_int (int): int that maps to the potential, e.g. 0 is quadratic.
        max_newton_iters (int): maximum number of Newton iterations.
        newton_tol (float): tolerance on Newton solve.
    Returns the solution and a status: 0 converged, 1 max Newton iterations reached, 2 minimum backtracking alpha reached.
    The caller raises the error outside the prange loop (see backtracking_step_size).
    """

    current_x = np.copy(x_m)

    for _ in range(max_newton_iters):
        v_prime = forces.evaluate_force(current_x, potential_int, 1)
        v_double_prime = forces.evaluate_force(current_x, potential_int, 2)

        hess, coulomb = construct_hess_coulomb(current_x, dt, v_double_prime)
        nablaG = (current_x - z_m)/dt - coulomb + 0.5*v_prime

        # Convergence check.
        if (np.max(np.abs(nablaG)) < newton_tol):
            return current_x, 0

        # Solve for inverse Hessian (no longer using CG).
        y = np.linalg.solve(hess, nablaG)

        # Backtracking search to avoid crossings.
        # Need to strictly avoid crossings for implicit step.
        proposed_x = np.zeros_like(current_x, dtype = np.float64)
        next_x, step_found = backtracking_step_size(current_x, proposed_x, y)
        if (not step_found):
            return current_x, 2

        current_x = np.copy(next_x)

    # Reaching here means the maximum number of Newton iterations was used without converging.
    return current_x, 1