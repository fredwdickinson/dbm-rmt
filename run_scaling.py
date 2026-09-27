import os
os.environ.setdefault("MKL_NUM_THREADS", "1") # Anaconda NumPy/SciPy usually use MKL.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1") # pip NumPy/SciPy use OpenBLAS.

import time
import json
import argparse
import numpy as np
from numba import njit, get_num_threads
from src.scaling import one_step_scaling

"""
Runs one (N, dt) config of the one-step experiment at a time.

Examples:
    python run_scaling.py --config configs/maimla_beta2.json
    python run_scaling.py --method maimla --N 50 100 200 400 --dt_powers -1 -0.5 --dt_constants 0.6 0.04
"""

@njit
def seed_numba(seed):
    np.random.seed(seed)

def log(message, log_path):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush = True)

    with open(log_path, "a") as f:
        f.write(line + "\n")

def results_filename(results_dir, method, M, N, dt_power, K, beta):
    # Full precision values are stored inside the file.
    return os.path.join(results_dir, f"{method}_M{M}_N{N}_p{dt_power:+.4f}_K{K:.4g}_b{beta:g}.npz")

# ==================================================
# ==================================================
# ==================================================

def run_single(method, M, N, dt_power, K, beta, seed):
    """
    Runs one_step_scaling for a single (N, dt_power, K) configuration.
    Parameters:
        method (str): method, mala or maimla.
        M (int): number of independent trials.
        N (int): dimension.
        dt_power (float): step size exponent, dt = K*N^dt_power.
        K (float): step size constant.
        beta (float): beta.
        seed (int): seed for both NumPy (tridiagonal sample) and Numba (proposal noise).
    Returns the average acceptance and the wall time in seconds.
    """

    np.random.seed(seed); seed_numba(seed)

    start = time.perf_counter()
    accepts = one_step_scaling(method, M, [N], [dt_power], [K], beta)
    wall_time = time.perf_counter() - start

    return accepts[0, 0], wall_time

def run_sweep(method, M, N_range, dt_powers, dt_constants, beta, seed, results_dir):
    """
    Loops over every (N, dt_power) pair, skipping any that already have a results file.
    Parameters:
        method (str): method, mala or maimla.
        M (int): number of independent trials.
        N_range (list): list of dimensions N.
        dt_powers (list): step size exponents, paired with dt_constants.
        dt_constants (list): step size constants, paired with dt_powers.
        beta (float): beta.
        seed (int): base seed, each configuration gets seed + its index in the grid.
        results_dir (str): folder for the .npz files and the log.
    """

    os.makedirs(results_dir, exist_ok = True)
    log_path = os.path.join(results_dir, "run_log.txt")

    configs = [(N, dt_power, K) for N in sorted(N_range) for (dt_power, K) in zip(dt_powers, dt_constants)]
    num_configs = len(configs)

    log(f"Starting {method.upper()}: M = {M}, beta = {beta}, {num_configs} configurations, Numba threads = {get_num_threads()}, "
        f"MKL_NUM_THREADS = {os.environ.get('MKL_NUM_THREADS')}, OPENBLAS_NUM_THREADS = {os.environ.get('OPENBLAS_NUM_THREADS')}.", log_path)

    # Warm-up so Numba compile time is not counted in the first configuration.
    start = time.perf_counter()
    N_0, dt_power_0, K_0 = configs[0]
    try:
        one_step_scaling(method, 2, [N_0], [dt_power_0], [K_0], beta)
    except ValueError:
        pass # Only here to compile, failures are handled properly in the main loop.
    log(f"Compiled in {time.perf_counter() - start:.1f}s.", log_path)

    num_done = 0; num_skipped = 0; num_failed = 0
    sweep_start = time.perf_counter()

    for index, (N, dt_power, K) in enumerate(configs):
        path = results_filename(results_dir, method, M, N, dt_power, K, beta)
        label = f"[{index + 1}/{num_configs}] N = {N}, dt_power = {dt_power:+.4f}, K = {K:.4g}"

        if (os.path.exists(path)):
            num_skipped += 1
            log(f"{label}: already done, skipping.", log_path)
            continue

        config_seed = seed + index
        dt = K*N**dt_power

        try:
            avg_accept, wall_time = run_single(method, M, N, dt_power, K, beta, config_seed)
        except ValueError as error:
            num_failed += 1
            log(f"{label}: FAILED ({error}). No file saved, will retry on the next run.", log_path)
            continue

        temp_path = path[:-4] + ".tmp.npz"
        np.savez(temp_path, avg_accept = avg_accept, method = method, M = M, N = N,
                 dt_power = dt_power, K = K, dt = dt, beta = beta, seed = config_seed,
                 wall_time = wall_time, num_threads = get_num_threads())
        os.replace(temp_path, path)

        num_done += 1
        log(f"{label}: dt = {dt:.3e}, avg accept = {avg_accept:.4f}, took {wall_time:.1f}s.", log_path)

    total_time = time.perf_counter() - sweep_start
    log(f"Finished: {num_done} run, {num_skipped} skipped, {num_failed} failed, in {total_time/60:.1f} min.", log_path)

# ==================================================
# ==================================================
# ==================================================

def load_config(config_path):
    """
    Loads a JSON experiment config. Keys match the run_sweep arguments.
    Extra keys (e.g. "tuning") are allowed and ignored, they are just kept for the record.
    Parameters:
        config_path (str): path to the .json file.
    """

    with open(config_path) as f:
        config = json.load(f)

    required = ["method", "M", "N", "dt_powers", "dt_constants", "beta"]
    missing = [key for key in required if key not in config]

    if (missing):
        raise ValueError(f"Config {config_path} is missing: {missing}")

    if (len(config["dt_powers"]) != len(config["dt_constants"])):
        raise ValueError("dt_powers and dt_constants must be the same length (they are paired).")

    config.setdefault("seed", 0); config.setdefault("results_dir", "results")
    config["method"] = config["method"].lower()

    if (config["method"] not in ["mala", "maimla"]):
        raise ValueError(f"Not supported method: {config['method']}")

    return config

def load_results(results_dir, method, M, N_range, dt_powers, dt_constants, beta):
    """
    Loads a finished sweep back into the same shape one_step_scaling returns, for plotting in a notebook.
    Missing or failed configurations are NaN.
    Returns accepts, shape (num_powers, num_dimensions).
    """

    accepts = np.full((len(dt_powers), len(N_range)), np.nan, dtype = np.float64)

    for i, (dt_power, K) in enumerate(zip(dt_powers, dt_constants)):
        for j, N in enumerate(N_range):
            path = results_filename(results_dir, method, M, N, dt_power, K, beta)
            if (os.path.exists(path)):
                accepts[i, j] = np.load(path)["avg_accept"]

    return accepts

if __name__ == "__main__":
    # Only accept config files.
    parser = argparse.ArgumentParser(description = "One-step acceptance scaling experiment.")
    parser.add_argument("--config", type = str, required = True, help = "JSON config file, e.g. configs/maimla_beta2.json.")
    args = parser.parse_args()

    config = load_config(args.config)

    # Keep a copy of the settings next to the results.
    os.makedirs(config["results_dir"], exist_ok = True)
    with open(os.path.join(config["results_dir"], "config_used.json"), "w") as f:
        json.dump(config, f, indent = 4)

    run_sweep(config["method"], config["M"], config["N"], config["dt_powers"], config["dt_constants"],
              config["beta"], config["seed"], config["results_dir"])