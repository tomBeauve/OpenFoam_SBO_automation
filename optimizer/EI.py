from scipy.stats import norm
from .kriging import predict_kriging
import numpy as np
from scipy.optimize import differential_evolution
from scipy.optimize import minimize


def compute_expected_improvement(x_predict, model, X, Y):
    # predicted value y_hat and std dev s_hat at the point x_predict
    y_hat, s_hat2 = predict_kriging(x_predict, model, X, Y)
    s_hat = np.sqrt(s_hat2)
    y_min = np.min(Y)    # minimum of observed results

    # closed form expression of the expectation of improvement I=max(0, y_min-y_hat)
    if s_hat == 0:
        return 0.0
    z = (y_min - y_hat)/s_hat

    EI = s_hat * (z * norm.cdf(z) + norm.pdf(z))
    return EI


"""Select next point must find the GLOBAL minimum of the EI function;
    as gradient-based algorithms are only good at finding local optima,
    either use a genetic algorithm, or use a gradient-based algo coupled
    with multi-start DoE-like to find regions of local minima"""


def select_next_point_EI_genetic(model, X, Y, bounds):
    """
        Maximizes EI using a genetic algorithm.
    """

    def objective(x):
        # to find the point that MAXIMIZES the EI over the design space and
        # as optimization algo are made for minimization, objective = - EI
        return - compute_expected_improvement(x, model, X, Y)

    # Use Differential Evolution for a global search
    result = differential_evolution(
        objective, bounds, popsize=20, polish=True, tol=1e-3)

    return result.x, -result.fun  # Return the best x and the max EI value


def select_next_point_EI_BFGS(model, X, Y, bounds, n_restarts=5):
    """
    Maximizes EI using a Multi-Start L-BFGS-B gradient descent.
    """
    def objective(x):
        return -compute_expected_improvement(x, model, X, Y)

    n_dim = len(bounds)

    # 1. Generate a fast, cheap grid of 1000 random points to map the landscape
    lower_bounds = [b[0] for b in bounds]
    upper_bounds = [b[1] for b in bounds]
    candidates = np.random.uniform(lower_bounds, upper_bounds, (1000, n_dim))

    # 2. Evaluate the EI for all candidates
    ei_values = np.array([objective(x) for x in candidates])

    # 3. Select the best starting points (the ones with the most negative EI)
    best_indices = np.argsort(ei_values)[:n_restarts]
    starting_points = candidates[best_indices]

    best_x = None
    best_ei = np.inf

    # 4. Run L-BFGS-B gradient descent from those strategic seeds
    for x0 in starting_points:
        result = minimize(
            objective,
            x0,
            bounds=bounds,
            method='L-BFGS-B',
            options={'ftol': 1e-4, 'disp': False}
        )
        # Save the global best result
        if result.fun < best_ei:
            best_ei = result.fun
            best_x = result.x

    return best_x, -best_ei
