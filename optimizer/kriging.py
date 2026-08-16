from scipy.optimize import minimize
import numpy as np
from scipy.optimize import differential_evolution
from scipy.spatial.distance import pdist, squareform

"""
def fit_kriging(X, Y, p=2):  # p not used

    n_sample, n_dim = np.shape(X)
    one = np.ones((n_sample, 1))

    def compute_cor_matrix(thetas):
        R = np.zeros((n_sample, n_sample))
        for k in range(n_dim):
            # Calculate component-wise squared distances for dimension k
            dist_k = squareform(pdist(X[:, k:k+1], 'sqeuclidean'))
            R -= thetas[k] * dist_k

        # compute the matrix &   add a small "nugget" for stability
        R = np.exp(R) + np.eye(n_sample) * 1e-6
        return R

    def compute_NLL(thetas):
        R = compute_cor_matrix(thetas)

        try:
            # Step 1: Cholesky Decomposition
            L = np.linalg.cholesky(R)

            # Step 2: Compute mu_hat
            inv_R_one = np.linalg.solve(R, one)
            inv_R_y = np.linalg.solve(R, Y)

            mu_hat = (one.T @ inv_R_y) / (one.T @ inv_R_one)

            # Step 3: Compute sigma_sq_hat
            error = Y - one @ mu_hat
            sigma_sq_hat = (1/n_sample) * (error.T @ np.linalg.solve(R, error))

            # Step 4: Calculate NLL using the diagonal of L &sigma_sq_hat
            # det(R) = (prod(diag(L)))^2 => log(det(R)) = 2 * sum(log(diag(L)))
            log_det_R = 1/2 * 2 * np.sum(np.log(np.diag(L)))
            NLL = n_sample/2 * \
                np.log(sigma_sq_hat[0, 0]) + \
                log_det_R
            return NLL

        except np.linalg.LinAlgError:
            return 1e10

    bounds = [(-3, 2)] * n_dim
    # Uses genetic algorithm to find the global minimum thetas that minimize the NLL
    result = differential_evolution(
        compute_NLL, bounds, popsize=100, polish=True)

    # Extract optimal values to be returned
    optimal_theta = 10**result.x
    optimal_NLL = result.fun
    optimal_R = compute_cor_matrix(optimal_theta)
    optimal_R_inv = np.linalg.inv(optimal_R)
    optimal_mu_hat = (one.T @ optimal_R_inv @ Y) / \
        (one.T @ optimal_R_inv @ one)

    optimal_sigma_sq_hat = (1/n_sample) * ((Y - one @ optimal_mu_hat).T @
                                           optimal_R_inv @ (Y - one @ optimal_mu_hat))
    # they are scalars but numpy makes it a 1x1 array
    optimal_mu_hat = optimal_mu_hat[0, 0]
    optimal_sigma_sq_hat = optimal_sigma_sq_hat[0, 0]

    return {
        "theta": optimal_theta,
        "mu": optimal_mu_hat,
        "sigma_sq": optimal_sigma_sq_hat,
        "R_inv": optimal_R_inv,
        "NLL": optimal_NLL
    }

"""


def fit_kriging(X, Y, p=2):
    n_sample, n_dim = np.shape(X)
    one = np.ones((n_sample, 1))

    # PRECOMPUTE DISTANCES ONCE: Cache component-wise distance matrices outside the objective function
    dist_matrices = []
    for k in range(n_dim):
        dist_k = squareform(pdist(X[:, k:k+1], 'sqeuclidean'))
        dist_matrices.append(dist_k)

    def compute_cor_matrix(thetas):
        R = np.zeros((n_sample, n_sample))
        for k in range(n_dim):
            R -= thetas[k] * dist_matrices[k]  # Use precomputed distances

        R = np.exp(R) + np.eye(n_sample) * 1e-6
        return R

    def compute_NLL(thetas):
        R = compute_cor_matrix(thetas)
        try:
            L = np.linalg.cholesky(R)
            inv_R_one = np.linalg.solve(R, one)
            inv_R_y = np.linalg.solve(R, Y)

            mu_hat = (one.T @ inv_R_y) / (one.T @ inv_R_one)

            error = Y - one @ mu_hat
            sigma_sq_hat = (1/n_sample) * (error.T @ np.linalg.solve(R, error))

            log_det_R = np.sum(np.log(np.diag(L))) * 2
            NLL = n_sample/2 * np.log(sigma_sq_hat[0, 0]) + log_det_R
            return NLL

        except np.linalg.LinAlgError:
            return 1e10

    bounds = [(-3, 2)] * n_dim

    # Optional: Slightly reduce popsize or maxiter for speed if scaling past 100 points
    result = differential_evolution(
        compute_NLL, bounds, popsize=50, polish=True, tol=1e-4)

    optimal_theta = 10**result.x
    optimal_NLL = result.fun
    optimal_R = compute_cor_matrix(optimal_theta)

    # Use Cholesky/Solve instead of explicit np.linalg.inv for final inversion stability and speed
    L_opt = np.linalg.cholesky(optimal_R)
    optimal_R_inv = np.linalg.cholesky_inv(L_opt) if hasattr(
        np.linalg, 'cholesky_inv') else np.linalg.inv(optimal_R)

    optimal_mu_hat = (one.T @ optimal_R_inv @ Y) / \
        (one.T @ optimal_R_inv @ one)

    optimal_sigma_sq_hat = (1/n_sample) * ((Y - one @ optimal_mu_hat).T @
                                           optimal_R_inv @ (Y - one @ optimal_mu_hat))

    optimal_mu_hat = optimal_mu_hat[0, 0]
    optimal_sigma_sq_hat = optimal_sigma_sq_hat[0, 0]

    return {
        "theta": optimal_theta,
        "mu": optimal_mu_hat,
        "sigma_sq": optimal_sigma_sq_hat,
        "R_inv": optimal_R_inv,
        "NLL": optimal_NLL
    }


def predict_kriging(x_predict, model, X, Y):
    """
    Predict the value and uncertainty at a new design point using the fitted Kriging model.
    Parameters:
    x_predict: The new design point to evaluate
    model: The dictionary returned by your fit_kriging function
    X: The training input data used to fit the model
    Y: The training output data used to fit the model
    Returns:
    y_hat: The predicted value at x_predict
    var: The predicted variance (uncertainty) at x_predict
    """

    # 1. Compute correlation vector r between x_predict and training data X
    # r_i = exp(-sum(theta_j * (x_predict - x_ij)^2))
    dist = (X - x_predict)**2
    r = np.exp(-np.sum(model['theta'] * dist, axis=1)).reshape(-1, 1)

    # 2. Mean prediction (The interpolated value)
    y_hat = model['mu'] + r.T @ model['R_inv'] @ (Y - model['mu'])

    # 3. Variance prediction (The uncertainty/error estimate)
    # var = sigma2 * (1 - r.T * R_inv * r)
    var = model['sigma_sq'] * (1 - r.T @ model['R_inv'] @ r)

    return y_hat[0, 0], var[0, 0]


def optimal_point_kriging(model, X, Y, bounds, n_restarts=5):
    """
    Find the point that minimizes the predicted value of the Kriging model.
    Using a Multi-Start L-BFGS-B gradient descent.
    """
    def objective(x):
        y_hat, s2 = predict_kriging(x, model, X, Y)
        return y_hat

    n_dim = len(bounds)

    # 1. Generate a fast, cheap grid of 1000 random points to map the landscape
    lower_bounds = [b[0] for b in bounds]
    upper_bounds = [b[1] for b in bounds]
    candidates = np.random.uniform(
        lower_bounds, upper_bounds, (1000, n_dim))

    # 2. Evaluate the EI for all candidates
    predict_values = np.array([objective(x) for x in candidates])

    # 3. Select the best starting points (the ones with the most negative EI)
    best_indices = np.argsort(predict_values)[:n_restarts]
    starting_points = candidates[best_indices]

    best_x = None
    best_predict = np.inf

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
        if result.fun < best_predict:
            best_predict = result.fun
            best_x = result.x

    return best_x, best_predict


def cross_validation_kriging(model, X, Y):
    # Leave-One-Out Cross-Validation (LOOCV) RMSE
    R_inv = model['R_inv']
    one = np.ones((len(Y), 1))
    errors_cv = (R_inv @ (Y - one * model['mu'])
                 ) / np.diag(R_inv).reshape(-1, 1)
    rmse_cv = np.sqrt(np.mean(errors_cv**2))

    return rmse_cv


def fit_kriging_BFGS(X, Y, p=2):
    """
    Fit a Kriging model using Multi-Start L-BFGS-B optimization to minimize the Negative Log-Likelihood (NLL).
    This function replaces the Differential Evolution approach with a more efficient Multi-Start L-BFGS-B gradient descent.
    Parameters:
    X: Input data (design points)
    Y: Output data (observations)
    p: Not used, kept for compatibility
    Returns:
    A dictionary containing the fitted Kriging model parameters:
    - theta: Optimal hyperparameters for the correlation function
    - mu: Estimated global mean of the process
    - sigma_sq: Estimated process variance
    - R_inv: Inverse of the correlation matrix
    - NLL: Minimum Negative Log-Likelihood value achieved
    """
    n_sample, n_dim = np.shape(X)
    one = np.ones((n_sample, 1))

    # precompute the squared distance matrices
    dist_matrices = []
    for k in range(n_dim):
        dist_k = squareform(pdist(X[:, k:k+1], 'sqeuclidean'))
        dist_matrices.append(dist_k)

    def compute_cor_matrix(thetas):
        R = np.zeros((n_sample, n_sample))
        for k in range(n_dim):
            # Scale the precomputed distance matrices by the hyperparameter theta_k
            R -= thetas[k] * dist_matrices[k]

        # Reconstruct the exponential kernel and add the nugget term (1e-6) for numerical stability
        R = np.exp(R) + np.eye(n_sample) * 1e-6
        return R

    def compute_NLL(log_thetas):
        # We perform optimization in log10 space to keep gradients well-scaled for L-BFGS-B.
        # This converts the search array back to linear space for the math.
        thetas = 10**log_thetas
        R = compute_cor_matrix(thetas)

        try:
            # 1. Cholesky Decomposition
            L = np.linalg.cholesky(R)

            # 2. Solve linear systems efficiently without explicit matrix inversion
            inv_R_one = np.linalg.solve(R, one)
            inv_R_y = np.linalg.solve(R, Y)

            # 3. Calculate Global Mean (mu_hat)
            mu_hat = (one.T @ inv_R_y) / (one.T @ inv_R_one)

            # 4. Calculate Process Variance (sigma_sq_hat)
            error = Y - one @ mu_hat
            sigma_sq_hat = (1/n_sample) * (error.T @ np.linalg.solve(R, error))

            # 5. Calculate the Negative Log-Likelihood (NLL)
            # The determinant term simplifies from 0.5 * log(det(R)) to the sum of the log of L's diagonal
            log_det_term = np.sum(np.log(np.diag(L)))
            NLL = (n_sample / 2) * np.log(sigma_sq_hat[0, 0]) + log_det_term
            return NLL

        except np.linalg.LinAlgError:
            # Return a heavy penalty if the matrix loses positive-definiteness
            return 1e10

    # Bounds definition for thetas in log10 space (searching between 10^-3 and 10^2)
    bounds = [(-3, 2)] * n_dim

    # MULTI-START GRADIENT DESCENT
    n_restarts = 5      # Number of L-BFGS-B runs from different seed points
    n_candidates = 200  # Number of random points to sample the NLL landscape

    # 1. Generate a uniform grid of candidates across the log10 design space
    lower_bounds = [b[0] for b in bounds]
    upper_bounds = [b[1] for b in bounds]
    candidates = np.random.uniform(
        lower_bounds, upper_bounds, (n_candidates, n_dim))

    # 2. Evaluate the NLL equation for all candidate seeds
    nll_values = np.array([compute_NLL(cand) for cand in candidates])

    # 3. Identify the best starting coordinates (the deepest basins on the NLL landscape)
    best_indices = np.argsort(nll_values)[:n_restarts]
    starting_points = candidates[best_indices]

    best_log_theta = None
    best_NLL = np.inf

    # 4. Run L-BFGS-B specifically from those high-potential locations
    for x0 in starting_points:
        # L-BFGS-B approximates the Hessian matrix numerically via finite differences
        result = minimize(
            compute_NLL,
            x0,
            bounds=bounds,
            method='L-BFGS-B',
            options={'disp': False, 'ftol': 1e-6}
        )

        # Retain the global optimum found across all restarts
        if result.fun < best_NLL:
            best_NLL = result.fun
            best_log_theta = result.x

    # ANALYTICAL RESOLUTION OF MATRICES
    optimal_theta = 10**best_log_theta
    optimal_R = compute_cor_matrix(optimal_theta)

    # Final Cholesky decomposition using the absolute optimal hyperparameters
    L_opt = np.linalg.cholesky(optimal_R)
    optimal_R_inv = np.linalg.cholesky_inv(L_opt) if hasattr(
        np.linalg, 'cholesky_inv') else np.linalg.inv(optimal_R)

    # Final scalar parameters
    optimal_mu_hat = (one.T @ optimal_R_inv @ Y) / \
        (one.T @ optimal_R_inv @ one)
    optimal_sigma_sq_hat = (1/n_sample) * ((Y - one @ optimal_mu_hat).T @
                                           optimal_R_inv @ (Y - one @ optimal_mu_hat))

    return {
        "theta": optimal_theta,
        "mu": optimal_mu_hat[0, 0],
        "sigma_sq": optimal_sigma_sq_hat[0, 0],
        "R_inv": optimal_R_inv,
        "NLL": best_NLL
    }
