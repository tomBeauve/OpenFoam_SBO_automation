import os
import csv
import subprocess
import numpy as np
import pandas as pd
from pathlib import Path
# optimizer import
from optimizer.LHS import generate_optimal_LHS
from optimizer.kriging import fit_kriging_BFGS, optimal_point_kriging
from optimizer.EI import select_next_point_EI_BFGS
from live_plot import update_live_dashboard


# Import custom modules for geometry generation
from Geometry_Engine.generator import generateWing


# ==========================================
# CONFIGURATION & PATHS
# ==========================================
ROOT_DIR = Path(__file__).resolve().parent  # current directory
CASE_DIR = ROOT_DIR / "Evaluation_Dir"      # OpenFoam case dir
ARCHIVE_DIR = ROOT_DIR / "archive"          # archive dir
CSV_LOG = ROOT_DIR / "output_history.csv"   # csv history file


# PARAMETERS & BOUNDS
PARAM_KEYS = ['AOA0', 'AOA1', 'AOA2', 'dx1', 'dy1', 'dx2', 'dy2', 'c1', 'c2']
BOUNDS = np.array([
    [-6.0, 2.0],
    [0.0, 20.0],
    [10.0, 50.0],
    [-50.0, 10.0],
    [10.0, 35.0],
    [-25.0, 5.0],
    [5.0, 25.0],
    [80.0, 150.0],
    [50.0, 100.0]
])
N_DIM = len(PARAM_KEYS)

# NUMBER OF SIMS FOR INITIAL DOE AND TOTAL
N_SIM_DOE = 180
N_SIM_TOTAL = 250

# ==========================================
# ==========================================


# ==========================================
# Edit this according to your case
# ==========================================
def generate_geometry(params_dict):
    """Standardized geometry generator interface linking to custom interface"""
    # (chord, AoA, dx, dy) (mm, deg, mm, mm)
    mainWing = (200, params_dict['AOA0'], 200, 100)
    f1 = (params_dict['c1'], params_dict['AOA0'],
          params_dict['dx1'], params_dict['dy1'])
    f2 = (params_dict['c2'], params_dict['AOA0'], -
          params_dict['dx2'], params_dict['dy2'])
    generateWing(mainWing, f1, f2)
    return


# ==========================================
# Edit this according to your case
# ==========================================
def objective_func(cl, cd):
    """Objective function to minimize"""
    return cl


def init_csv():
    """Initializes the CSV log file if it doesn't already exist."""
    if not CSV_LOG.exists():
        with open(CSV_LOG, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Iteration"] + PARAM_KEYS + ["Cl", "Cd"])


def extract_results():
    """Extracts force coefficients from the OpenFOAM post-process log."""
    foam_log = ARCHIVE_DIR / "log.foamPostProcess"
    if not foam_log.exists():
        print(f"Warning: {foam_log.name} not found.")
        return None, None

    cl, cd = None, None
    captured = False

    with open(foam_log, 'r') as f:
        for line in f:
            if "forceCoeffsIncompressible write:" in line:
                captured = True
                continue
            if captured:
                if "Cd" in line:
                    cd = float(line.split("=")[1])
                if "Cl" in line and "Cl(" not in line:
                    cl = float(line.split("=")[1])
                    break
    return cl, cd


def evaluate_design(params_dict, iteration):
    """Executes the full CFD workflow: Geometry -> Mesh & Solve -> Extract."""
    print(f"\n========================================")
    print(f"--- Executing Iteration {iteration} ---")
    print(f"Parameters: {params_dict}")
    print(f"========================================")

    # ==========================================
    # 1. Generate Geometry
    # ==========================================
    try:
        generate_geometry(params_dict)

    except Exception as e:
        print(f"Geometry Generation Failed: {e}")
        return None, None

    # ==========================================
    # 2. Run Mesh & CFD Pipeline via Bash
    # ==========================================
    result = subprocess.run(
        ["bash", "meshAndRun"],
        cwd=CASE_DIR,
        text=True,
        capture_output=True
    )

    if result.returncode != 0:
        print(f"Iteration {iteration} failed during execution!")
        print(result.stderr[-500:])  # Print tail of error output
        return None, None

    # ==========================================
    # 3. Extract Outputs
    # ==========================================
    cl, cd = extract_results()
    if cl is None or cd is None:
        print("Failed to parse force coefficients from log.")
        return None, None

    # ==========================================
    # 4. Log to CSV
    # ==========================================
    row_data = [iteration] + [params_dict[k] for k in PARAM_KEYS] + [cl, cd]
    with open(CSV_LOG, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(row_data)

    print(f"Success -> Cl: {cl:.4f} | Cd: {cd:.4f}")
    return cl, cd


def load_history():
    """Reads previously saved simulation history from CSV."""
    if not CSV_LOG.exists():
        return [], np.array([]), np.array([])

    data = pd.read_csv(CSV_LOG)
    if data.empty:
        return [], np.array([]), np.array([])

    params_list = data[PARAM_KEYS].to_dict('records')
    cl_history = data['Cl'].values
    cd_history = data['Cd'].values

    return params_list, cl_history, cd_history


def evaluate_DOE():
    """Runs the initial Design of Experiments via Latin Hypercube Sampling."""
    global iter_count
    params_list = []
    CL_DOE = np.array([])
    CD_DOE = np.array([])
    best_result = +np.inf

    # "Optimal" Latin Hypercube Sample Generation
    doe_array = generate_optimal_LHS(
        n_sample=N_SIM_DOE, n_dim=N_DIM, bounds=BOUNDS)

    # Samples evaluation
    for row in doe_array:
        # Retrieves parameters of this sample
        params_dict = {PARAM_KEYS[i]: round(
            float(row[i]), 1) for i in range(N_DIM)}
        # Evaluates the sample
        cl, cd = evaluate_design(params_dict, iter_count)

        if cl is not None:
            params_list.append(params_dict)
            CL_DOE = np.append(CL_DOE, cl)
            CD_DOE = np.append(CD_DOE, cd)
            # save the best design
            result = objective_func(cl, cd)
            if result < best_result:
                best_result = result
                subprocess.run(
                    ["bash", "copyBestDesign"],
                    cwd=ROOT_DIR,
                    text=True,
                    capture_output=True
                )
            iter_count += 1

    return params_list, CL_DOE, CD_DOE


def main():
    global iter_count

    # Initializes the csv log file for history
    init_csv()

    # Initializes the best design trackers
    best_objective = None
    best_design_index = None

    # ==========================================
    # 1. Load existing history or run DOE phase
    # ==========================================
    params_history, history_CL, history_CD = load_history()

    iter_count = len(params_history) + 1

    if len(params_history) == 0:
        # If no previous runs registered in history file, run a DOE
        print("--- Starting Latin Hypercube Sampling (DOE) Phase ---")
        params_history, cl_doe, cd_doe = evaluate_DOE()
        results_history = objective_func(cl_doe, cd_doe).reshape(-1, 1)
    else:
        results_history = objective_func(history_CL, history_CD).reshape(-1, 1)

    # Format sample parameters into a 2D numpy array for Kriging compatibility
    samples_array = np.array([[d[k] for k in PARAM_KEYS]
                             for d in params_history])

    best_objective = np.min(results_history)
    best_design_index = np.argmin(results_history) + 1

    # ==========================================
    # 2. Fit surrogate model
    # ==========================================
    print("\n--- Starting Kriging Optimization Phase ---")
    surrogate_model = fit_kriging_BFGS(samples_array, results_history)

    remaining_sims = N_SIM_TOTAL - len(params_history)

    # starts optimization loop
    for i in range(remaining_sims):
        print(f"\nOptimization Step {i+1}/{remaining_sims}")

        # Select next evaluation point using Expected Improvement
        sample_new_array, _ = select_next_point_EI_BFGS(
            surrogate_model, samples_array, results_history, BOUNDS)
        # converted into dict for compatibility
        sample_new_dict = {PARAM_KEYS[j]: round(
            float(sample_new_array[j]), 1) for j in range(N_DIM)}

        # design is evaluated
        cl_new, cd_new = evaluate_design(sample_new_dict, iteration=iter_count)

        if cl_new is None:
            print("Skipping failed evaluation point update.")
            continue

        result_new = objective_func(cl_new, cd_new)

        # Update tracking pools
        params_history.append(sample_new_dict)
        samples_array = np.array([[d[k] for k in PARAM_KEYS]
                                 for d in params_history])
        results_history = np.vstack(
            [results_history, np.array(result_new).reshape(1, 1)])

        if result_new < best_objective:
            best_objective = result_new
            best_design_index = iter_count
            subprocess.run(
                ["bash", "copyBestDesign"],
                cwd=ROOT_DIR,
                text=True,
                capture_output=True
            )

        # Retrain surrogate model with new data point
        surrogate_model = fit_kriging_BFGS(samples_array, results_history)

        update_live_dashboard(
            params_history=params_history,
            results_history=results_history,
            surrogate_model=surrogate_model,
            param_keys=PARAM_KEYS,
            x_idx=0,  # AOA_MAIN
            y_idx=1  # AOA_F1
        )
        iter_count += 1

    # ==========================================
    # 3. Finalize and extract optimal parameters
    # ==========================================
    optimal_design_array, optimal_objective = optimal_point_kriging(
        surrogate_model, samples_array, results_history, BOUNDS
    )

    optimal_design_dict = {PARAM_KEYS[j]: float(
        optimal_design_array[j]) for j in range(N_DIM)}

    print("\n========================================")
    print("OPTIMIZATION COMPLETE")
    print("========================================")
    for k, v in optimal_design_dict.items():
        print(f"Optimal {k}: {v:.4f}")
    print(f"Optimal objective value: {optimal_objective:.4f}")


if __name__ == "__main__":
    iter_count = 1
    main()
