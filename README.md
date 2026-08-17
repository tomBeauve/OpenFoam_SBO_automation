# Surrogate-Based Aerodynamic Optimization Pipeline

## Overview
This repository contains a fully automated, surrogate-based optimization pipeline designed for computational fluid dynamics (CFD). It couples a Python surrogate-based optimization architecture with OpenFOAM as solver and gmsh as mesher. The optimizer utilizes Expected Improvement (EI) and a Gaussian Process (Kriging) model to locate global optima under a constrained computational simulation budget.

## Architecture and Customization Note
The current repository is structurally configured for a specific 2-dimensional parametric multi-element airfoil workflow (optimizing main plane and flap angles of attack, as well as slot-gap coordinates). The geometry engine relies on gmsh and OpenFoam alias location specific to my local environment, and the evaluations are tailored to a custom OpenFOAM case structure. I use OpenFoam 12.

However, the mathematical optimization framework is strictly decoupled from the physical solver. The objective function interface as well as geometry engine are made to be easily re-parameterized according to the use case.

## Core File Structure
```text
master_optimizer.py # Core execution loop and objective tracking
copyBestDesign.sh         # Bash utility for OpenFOAM state archiving
optimizer/
├── kriging.py                # Gaussian Process mathematical formulation
├── EI.py                     # Acquisition function and spatial proximity filter
└── LHS.py                    # DoF generation via Latin Hypercube Sampling
Geometry_Engine/
├── generator.py              # Geometry change calling other python scripts spcecific to my case
└── templates/
Evaluation_Dir/               # CFD OpenFoam case for current evaluation, following traditional OpenFoam structure
└── meshAndRun.sh             # mesh and solve automation script of gmsh and openfoam
```
* **`master_optimizer.py`** 
  The core execution loop. It initializes the Latin Hypercube Sampling (DOE) phase, manages the objective function evaluation calls, sequentially updates the Kriging surrogate, and tracks the global optimum across iterations.
* **`kriging.py`** 
  Contains the mathematical formulation for the Gaussian Process Regression model.
* **`EI.py`** 
  Houses the Expected Improvement acquisition function. It features a multi-start L-BFGS-B search algorithm to maximize the EI across the continuous surrogate map.
* **`copyBestDesign.sh`** 
  A bash utility triggered iteratively by the master script. It copies the highest-performing CFD evaluation into an isolated `lastBestDesign/` directory to preserve the exact mesh and dictionary states for physical validation.
* **`generator.py`** 
  Python functions governing coordinate transformations (scaling, angle of attack rotation, translations) that generate geometry files directly into the active working directory. Can be adapted to any custom use case.

## Mathematical Features

* **Multi-Start Gradient Descent:** Replaces standard derivative-free stochastic algorithms with L-BFGS-B for high-speed convergence on the non-convex Kriging and EI surfaces.
* **Surrogate Visualization:** Generates offline 2D contour maps of the Kriging response surface and objective function convergence steps.

## Execution Requirements
Ensure Python 3.x, `scipy`, `numpy`, `pandas`, and `matplotlib` are installed. The physical CFD evaluations require OpenFOAM (I used v12) and Gmsh configured natively or via WSL.
Edit `meshAndRun.sh` according to your OpenFoam / gmsh installation and aliases & specific optimisation case requirements.
```bash
python master_optimizer.py
