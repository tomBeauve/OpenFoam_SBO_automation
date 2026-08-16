import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import time

# Import your custom kriging module (adjust the import path if your folder structure differs)
from optimizer.kriging import fit_kriging, predict_kriging, fit_kriging_BFGS


def plot_surrogate_slice(
    csv_path="output_history.csv",
    x_param="AOA_MAIN",
    y_param="AOA_F1",
    target_output="Cl",
    fixed_params=None,
    grid_resolution=100
):
    """
    Reads the optimization history CSV, fits a Kriging model, and plots a 2D 
    slice of the surrogate model while holding other parameters constant.

    Parameters:
    - csv_path: Path to the output history CSV file.
    - x_param: Parameter name to display on the X-axis.
    - y_param: Parameter name to display on the Y-axis.
    - target_output: The objective/response variable to model (e.g., 'Cl' or 'Cd').
    - fixed_params: Dict of {param_name: constant_value} for any other parameters.
                    If None or missing, defaults to the median value found in history.
    - grid_resolution: Number of evaluation points along each axis for the contour plot.
    """

    # 1. Load the history data
    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(
            f"Could not find history file at {csv_file.resolve()}")

    df = pd.read_csv(csv_file)

    # Identify parameter columns vs output columns
    # Assuming columns are: [Iteration, AOA_MAIN, AOA_F1, AOA_F2, Cl, Cd]
    all_columns = df.columns.tolist()

    # Exclude non-parameter columns if present
    exclude_cols = {"Iteration", "Cl", "Cd", "objective", "score"}
    param_keys = [col for col in all_columns if col not in exclude_cols]

    if x_param not in param_keys or y_param not in param_keys:
        raise ValueError(f"Selected parameters must be in {param_keys}")

    if target_output not in df.columns:
        raise ValueError(
            f"Target output '{target_output}' not found in CSV columns: {all_columns}")

    print(f"Loaded {len(df)} samples from {csv_file.name}")
    print(f"Active parameters: {param_keys}")

    # 2. Extract X (features) and Y (target) matrices for fit_kriging
    X = df[param_keys].values
    Y = df[[target_output]].values  # Must be shape (n_sample, 1)

    # 3. Fit the Kriging surrogate model
    print("Fitting Kriging surrogate model...")
    model = fit_kriging_BFGS(X, Y)
    print("Model training complete.")

    # 4. Handle fixed values for any dimensions not on X or Y axes
    if fixed_params is None:
        fixed_params = {}

    current_fixed = {}
    for param in param_keys:
        if param == x_param or param == y_param:
            continue
        if param in fixed_params:
            current_fixed[param] = fixed_params[param]
        else:
            # Default to the median value from history if not specified
            current_fixed[param] = float(df[param].median())
            print(
                f"Parameter '{param}' not fixed explicitly. Defaulting to median value: {current_fixed[param]:.4f}")

    # 5. Build a 2D evaluation grid
    x_min, x_max = df[x_param].min(), df[x_param].max()
    y_min, y_max = df[y_param].min(), df[y_param].max()

    # Add a slight padding to the grid bounds (5%)
    x_pad = (x_max - x_min) * 0.05 if x_max != x_min else 1.0
    y_pad = (y_max - y_min) * 0.05 if y_max != y_min else 1.0

    x_grid = np.linspace(x_min - x_pad, x_max + x_pad, grid_resolution)
    y_grid = np.linspace(y_min - y_pad, y_max + y_pad, grid_resolution)
    XX, YY = np.meshgrid(x_grid, y_grid)

    # Predict values across the grid
    ZZ = np.zeros_like(XX)
    ZZ_var = np.zeros_like(XX)

    # Map parameter names to their index in param_keys
    x_idx = param_keys.index(x_param)
    y_idx = param_keys.index(y_param)

    print("Evaluating surrogate model across the grid...")
    for i in range(grid_resolution):
        for j in range(grid_resolution):
            # Construct a full parameter vector matching training dimensions
            x_predict = np.zeros(len(param_keys))
            for p_name, p_idx in zip(param_keys, range(len(param_keys))):
                if p_name == x_param:
                    x_predict[p_idx] = XX[i, j]
                elif p_name == y_param:
                    x_predict[p_idx] = YY[i, j]
                else:
                    x_predict[p_idx] = current_fixed[p_name]

            y_hat, var_hat = predict_kriging(x_predict, model, X, Y)
            ZZ[i, j] = y_hat
            ZZ_var[i, j] = var_hat

    # 6. Plotting the Surrogate Map
    fig, ax = plt.subplots(figsize=(9, 7))

    # Filled contour map for predicted values
    contour = ax.contourf(XX, YY, ZZ, levels=50, cmap="viridis", alpha=0.85)
    cbar = fig.colorbar(contour, ax=ax)
    cbar.set_label(f"Predicted {target_output}", fontsize=11)

    # Overlay actual evaluated design points from history
    scatter_x = df[x_param].values
    scatter_y = df[y_param].values
    ax.scatter(
        scatter_x, scatter_y,
        color="red", edgecolor="black", s=40, zorder=5,
        label="Evaluated CFD Points"
    )

    # Format titles and labels
    fixed_str = ", ".join([f"{k} = {v:.2f}" for k, v in current_fixed.items()])
    ax.set_title(
        f"Kriging Surrogate Map: {target_output} vs {x_param} & {y_param}\n(Fixed: {fixed_str})", fontsize=12, pad=12)
    ax.set_xlabel(x_param, fontsize=11)
    ax.set_ylabel(y_param, fontsize=11)
    ax.legend(loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Example execution: Plotting Cl as a function of AOA_MAIN and AOA_F1, holding AOA_F2 fixed at 5.0
    startTime = time.time()
    plot_surrogate_slice(
        csv_path="AOA_results.csv",
        x_param="AOA_F1",
        y_param="AOA_F2",
        target_output="Cl",
        fixed_params={"AOA_MAIN": -2.0},
        grid_resolution=80
    )
    endTime = time.time()
    print("execution took ", endTime-startTime)
