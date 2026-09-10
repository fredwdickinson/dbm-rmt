import numpy as np
import matplotlib.pyplot as plt
from src import random_matrix
plt.style.use('style.mplstyle')

"""
Convenient plotter functions.
"""

def get_limiting_density(potential, resolution = 5000):
    """ 
    Always assumes the particles are on the smallest support e.g. [-2, 2] for semicircle.
    Parameters:
        potential (str): potential type (quadratic, quartic, ...)
        q (float): for mixed quartic V(x) = qx^2/2 + gx^4/4.
        g (float): for mixed quartic V(x) = qx^2/2 + gx^4/4.
        resolution (int): resolution of the support.
    """

    if (potential == "quadratic"):
        s = np.linspace(-2, 2, resolution)
        return s, random_matrix.semicircle_density(s)
    
    if (potential == "quartic"):
        # For now assume pure quartic case.
        q, g = 0.0, 1.0
        return random_matrix.quartic_density(q, g, resolution = resolution) # Returns s, density.
    
    else:
        raise NotImplementedError()

# ==================================================
# ==================================================
# ==================================================

def plot_hist(ax, eigenvalues, num_bins = 50, limiting_density = None, 
              lw = 1.5, edgecolor = "black", histcolor = "steelblue", alpha = 0.75):
    """
    Empirical histogram plotter with optional limiting law.
    Parameters:
        ax (matplotlib axes): plot axis.
        eigenvalues (ndarray): any shape.
        limiting_density (str): optional, pass "quadratic", "quartic" e.g.
        ... 
    """

    if (eigenvalues.ndim > 1):
        eigenvalues = eigenvalues.flatten()

    ax.hist(eigenvalues, bins = num_bins, density = True, 
            color = histcolor, edgecolor = edgecolor, alpha = alpha)
    
    if (limiting_density is not None):
        s, limiting_density = get_limiting_density(limiting_density)
        ax.plot(s, limiting_density, color = "red", lw = lw)

    ax.grid(False)
    ax.set_yticks([0, 0.3])

    return ax

def plot_gaps(ax, gaps, beta = None, num_bins = 50, 
              lw = 1.5, edgecolor = "black", histcolor = "steelblue", alpha = 0.75):
    """ 
    Empirical spacings plotter with optional Wigner's surmise.
    Parameters:
        ax (matplotlib axes): plot axis.
        gaps (ndarray): any shape.
        beta (float): optional, if given plots Wigner's surmise.
    """

    if (gaps.ndim > 1):
        gaps = gaps.flatten()

    ax.hist(gaps, bins = num_bins, density = True,
            color = histcolor, edgecolor = edgecolor, alpha = alpha)

    if (beta is not None):
        s = np.linspace(0, 3, 1000)
        surmise = random_matrix.wigner_surmise(s, beta)
        ax.plot(s, surmise, color = "red", lw = lw, label = rf"$\beta =$ {beta}")
        ax.legend(fontsize = 14)

    ax.grid(False)
    ax.set_yticks([0, 0.5, 1])

    return ax

def plot_accepts(ax, accepts):
    """
    Acceptance rate plotter.
    """
    x = list(range(accepts.shape[0]))

    ax.plot(x, accepts, label = "acceptance rate")
    ax.axhline(np.mean(accepts), color = "orange", linestyle = "--", lw = 1.5, label = f"average {np.mean(accepts):.2f}")
    ax.legend(loc = "upper right")

    return ax