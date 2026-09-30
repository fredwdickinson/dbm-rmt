import os
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
import json
import argparse
import numpy as np
from numba import get_num_threads
from scipy.stats import skew, kurtosis
from src.random_matrix import tridiagonal_beta_hermite
from src.integrators import maimla_proposal_info

"""
Experiment for the CLT question. Tracks the acceptance curve A(ell) for one MAIMLA proposal from an exact sample.
For each N the same exact samples and noise are used.

Same type of script as run_scaling.py .
Example:
    python run_asymptotics.py --config configs/asymptotics_beta2.json
"""

def log(message, log_path):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush = True)
    with open(log_path, "a") as f:
        f.write(line + "\n")

def results_filename(results_dir, N, ell):
    return os.path.join(results_dir, f"N{N}_ell{ell:.4g}.npz")

def load_config(config_path):
    with open(config_path) as f:
        config = json.load(f)

    required = ["beta", "dt_power", "N", "ells", "M"]
    missing = [key for key in required if key not in config]
    if (missing):
        raise ValueError(f"Config {config_path} is missing: {missing}")

    config.setdefault("seed", 0); config.setdefault("potential_int", 0)
    config.setdefault("newton_tol", 1e-9); config.setdefault("results_dir", "results/asymptotics")

    return config

# ==================================================
# ==================================================
# ==================================================

def run_experiment(config):
    """
    Loops over N (smallest first) and ell, saving one file per (N, ell).
    Parameters:
        config (dict): from load_config.
    """

    beta = config["beta"]; dt_power = config["dt_power"]; M = config["M"]
    N_range = config["N"]; ells = config["ells"]
    potential_int = config["potential_int"]; newton_tol = config["newton_tol"]
    results_dir = config["results_dir"]

    os.makedirs(results_dir, exist_ok = True)
    log_path = os.path.join(results_dir, "run_log.txt")
    with open(os.path.join(results_dir, "config_used.json"), "w") as f:
        json.dump(config, f, indent = 4)

    log(f"Starting: beta = {beta}, dt = ell^2/2 N^({dt_power:.4f}), M = {M}, {len(N_range)} N x {len(ells)} ell, "
        f"Numba threads = {get_num_threads()}.", log_path)

    # Warm-up so Numba compile time is not counted in the first run.
    start = time.perf_counter()
    x_warm = tridiagonal_beta_hermite(2, N_range[0], beta, normalised = True)
    maimla_proposal_info(x_warm, 1e-4, potential_int, beta, np.random.normal(0, 1, x_warm.shape), newton_tol)
    log(f"Compiled in {time.perf_counter() - start:.1f}s.", log_path)

    for j, N in enumerate(N_range):
        paths = [results_filename(results_dir, N, ell) for ell in ells]
        # Optionally only run a subset of N now. Seeds still use the position in the full N list.
        if ("run_N" in config and N not in config["run_N"]):
            continue
        
        if (all(os.path.exists(path) for path in paths)):
            log(f"N = {N}: all ell already done, skipping.", log_path)
            continue

        # Seeded by N.
        N_seed = config["seed"] + j
        np.random.seed(N_seed)
        x = tridiagonal_beta_hermite(M, N, beta, normalised = True)
        noise = np.random.normal(0.0, 1.0, (M, N))

        for ell, path in zip(ells, paths):
            if (os.path.exists(path)):
                continue

            dt = (0.5*ell**2)*N**dt_power
            start = time.perf_counter()

            try:
                delta, crossed, alphas, sq_jump = maimla_proposal_info(x, dt, potential_int, beta, noise, newton_tol)
            except ValueError as error:
                log(f"N = {N}, ell = {ell:.4g}: FAILED ({error}). No file saved, will retry on the next run.", log_path)
                continue

            wall_time = time.perf_counter() - start
            temp_path = path[:-4] + ".tmp.npz"

            np.savez(temp_path, delta = delta, crossed = crossed, alphas = alphas, sq_jump = sq_jump,
                     beta = beta, dt_power = dt_power, N = N, M = M, ell = ell, dt = dt, seed = N_seed,
                     potential_int = potential_int, wall_time = wall_time, num_threads = get_num_threads())
            os.replace(temp_path, path)

            log(f"N = {N}, ell = {ell:.4g}: dt = {dt:.3e}, A = {np.mean(alphas):.4f}, "
                f"crossing = {np.mean(crossed):.4f}, took {wall_time:.1f}s.", log_path)

    log("Finished.", log_path)

# ==================================================
# ==================================================
# ==================================================

def summarise(delta, crossed, alphas, sq_jump, dt):
    """
    Summary statistics for one (N, ell), Delta info for non-crossing proposals only. 
    """

    d = delta[~crossed]
    q25, q75 = np.percentile(d, [25, 75])

    return {"A": np.mean(alphas), "crossing": np.mean(crossed),
            "esjd": np.mean(alphas*sq_jump), "esjd_over_dt": np.mean(alphas*sq_jump)/dt,
            "mean": np.mean(d), "var": np.var(d, ddof = 1), "sd": np.std(d, ddof = 1),
            "robust_sd": (q75 - q25)/1.349, # Equals sd for a Gaussian, not affected by heavy tails.
            "mean_over_half_var": np.mean(d)/(0.5*np.var(d, ddof = 1)),
            "skewness": skew(d), "excess_kurtosis": kurtosis(d),
            "exp_minus_delta": np.sum(np.exp(-d))/delta.shape[0]} # E[exp(-Delta)], crossings count as 0.

def load_asymptotics(results_dir):
    """
    Loads a finished (or partly finished) experiment for the notebook.
    Returns the config and a dictionary of arrays, each of shape (num_N, num_ell), one per summary statistic.
    Missing (N, ell) are NaN.
    """

    with open(os.path.join(results_dir, "config_used.json")) as f:
        config = json.load(f)

    N_range = sorted(config["N"]); ells = sorted(config["ells"])
    summaries = {}

    for j, N in enumerate(N_range):
        for i, ell in enumerate(ells):
            path = results_filename(results_dir, N, ell)
            if (not os.path.exists(path)):
                continue

            data = np.load(path)
            summary = summarise(data["delta"], data["crossed"], data["alphas"], data["sq_jump"], float(data["dt"]))
            for key, value in summary.items():
                if (key not in summaries):
                    summaries[key] = np.full((len(N_range), len(ells)), np.nan)
                summaries[key][j, i] = value

    summaries["N"] = np.array(N_range); summaries["ell"] = np.array(ells)
    return config, summaries

# ====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Gaussian asymptotics experiment: A(ell) curves for MAIMLA.")
    parser.add_argument("--config", type = str, required = True, help = "JSON config file, e.g. configs/asymptotics_beta2.json.")
    args = parser.parse_args()

    run_experiment(load_config(args.config))