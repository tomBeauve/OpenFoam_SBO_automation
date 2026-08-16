import numpy as np
import matplotlib.pyplot as plt
from optimizer.kriging import predict_kriging


def update_live_dashboard(
    params_history,
    results_history,
    surrogate_model,
    param_keys,
    x_idx=0,
    y_idx=1,
    filename="live_dashboard.png"
):
    """
    Generates an offline dashboard visualizing the optimization convergence 
    and the 2D Kriging surrogate response surface.
    """
    # 1. Initialize headless figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    iterations = np.arange(1, len(results_history) + 1)
    obj_values = np.array(results_history).flatten()

    # Calculate the running minimum: min_{i <= k} f(x_i)
    running_min = np.minimum.accumulate(obj_values)

    # ==========================================
    # Subplot 1: Convergence History
    # ==========================================
    ax1.scatter(iterations, obj_values, color='k',
                alpha=0.5, label='Evaluations')
    ax1.step(iterations, running_min, where='mid',
             color='red', linewidth=2, label='Current Optimum')

    ax1.set_title("Objective Function Convergence")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Objective Value")
    ax1.grid(True, linestyle='--', alpha=0.6)

    # ==========================================
    # Subplot 2: 2D Surrogate Map
    # ==========================================
    # Extract historical coordinates for the scatter plot
    x_hist = [d[param_keys[x_idx]] for d in params_history]
    y_hist = [d[param_keys[y_idx]] for d in params_history]

    # Define grid boundaries with a 5% margin
    x_min, x_max = min(x_hist), max(x_hist)
    y_min, y_max = min(y_hist), max(y_hist)
    x_margin = (x_max - x_min) * 0.05 if x_max != x_min else 1.0
    y_margin = (y_max - y_min) * 0.05 if y_max != y_min else 1.0

    # 50x50 resolution is mathematically sufficient for a smooth Kriging contour
    x_grid = np.linspace(x_min - x_margin, x_max + x_margin, 50)
    y_grid = np.linspace(y_min - y_margin, y_max + y_margin, 50)
    XX, YY = np.meshgrid(x_grid, y_grid)
    ZZ = np.zeros_like(XX)

    # Reconstruct the historical X matrix and Y vector for prediction logic
    X_train = np.array([[d[k] for k in param_keys] for d in params_history])
    Y_train = np.array(results_history).reshape(-1, 1)

    # Extract the median value for any dimensions not actively being plotted (e.g., AOA_F2)
    fixed_values = [np.median(X_train[:, k]) for k in range(len(param_keys))]

    # Evaluate the Kriging model across the meshgrid
    for i in range(50):
        for j in range(50):
            x_predict = np.array(fixed_values)
            x_predict[x_idx] = XX[i, j]
            x_predict[y_idx] = YY[i, j]

            y_hat, _ = predict_kriging(
                x_predict, surrogate_model, X_train, Y_train)
            ZZ[i, j] = y_hat

    # Plot Contour
    contour = ax2.contourf(XX, YY, ZZ, levels=40, cmap="viridis", alpha=0.8)
    fig.colorbar(contour, ax=ax2, label="Predicted Objective")

    # Overlay the actual CFD evaluation points
    sc = ax2.scatter(x_hist, y_hist, c=obj_values,
                     cmap="viridis", edgecolors='black', s=50, zorder=3)

    # Highlight the absolute best design point in red
    best_idx = np.argmin(obj_values)
    ax2.scatter(x_hist[best_idx], y_hist[best_idx], color='red', marker='*',
                s=200, edgecolors='black', zorder=4, label='Global Best')

    ax2.set_title(
        f"Surrogate Response: {param_keys[y_idx]} vs {param_keys[x_idx]}")
    ax2.set_xlabel(param_keys[x_idx])
    ax2.set_ylabel(param_keys[y_idx])
    ax2.grid(True, linestyle='--', alpha=0.6)

    # Save and close to free memory
    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    plt.close(fig)
