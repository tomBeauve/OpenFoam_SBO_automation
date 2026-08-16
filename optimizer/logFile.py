import numpy as np
import os
import csv


def save_to_log(filename, iteration, x_coords, y_val):
    """Saves a single iteration result to a CSV file."""
    file_exists = os.path.isfile(filename)
    with open(filename, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            # Header: Iteration, x1, x2, ..., xN, Objective
            header = ["Iteration"] + \
                [f"x{j+1}" for j in range(len(x_coords))] + ["f(x)"]
            writer.writerow(header)
        writer.writerow([iteration] + list(x_coords) + [y_val])
