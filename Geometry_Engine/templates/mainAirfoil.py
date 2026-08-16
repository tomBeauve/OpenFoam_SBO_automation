import numpy as np
import pandas as pd
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent
csv_path = ENGINE_DIR / "airfoils" / "e423.csv"


def transform(data, chord, AoA, dx, dy):
    AoA = np.deg2rad(AoA)
    R = np.array([
        [np.cos(AoA), -np.sin(AoA)],
        [np.sin(AoA),  np.cos(AoA)]
    ])
    data = data @ R.T

    data *= chord/1000
    data[:, 0] += dx/1000
    data[:, 1] += dy/1000
    return data


def mainAirfoil(chord, AoA, dx, dy):
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    data[:, 1] = - data[:, 1]
    data = transform(data, chord, AoA, dx, dy)

    output_path = ENGINE_DIR / "mainAirfoil.geo"
    file = open(output_path, 'w')

    for i in range(len(data)):
        point = f'Point({str(1000+i+1)}) = '
        coord = f'{{{data[i][0]}, {data[i][1]}, 0}}; \n'
        file.write(point + coord)

    line = 'Line(1000) = {'

    for i in range(len(data)):
        if i == len(data) - 1:
            line = line + str(1000+i+1) + ', 1001};'
        else:
            line = line + str(1000 + i+1) + ', '

    file.write(line)
    file.close()


"""


def transform(data, chord, AoA, dx, dy):
    # Convert Angle of Attack to radians
    AoA = np.deg2rad(AoA)

    # Define the 2D rotation matrix
    R = np.array([
        [np.cos(AoA), -np.sin(AoA)],
        [np.sin(AoA),  np.cos(AoA)]
    ])

    # 1. Rotate the coordinates
    data = data @ R.T

    # 2. Scale to chord length (assuming input is normalized to 1.0, converting to meters)
    data *= chord / 1000.0

    # 3. Translate to absolute spatial coordinates
    data[:, 0] += dx / 1000.0
    data[:, 1] += dy / 1000.0

    return data


def mainAirfoil(chord, AoA, dx, dy, cut_fraction=0.995):
    # Load baseline coordinates
    data = np.loadtxt("airfoils/e423.csv", delimiter=",", skiprows=1)
    data[:, 1] = -data[:, 1]

    # --- MODIFICATION 1: Trailing Edge Truncation ---
    # Filter out points in the final 0.5% of the normalized chord
    data = data[data[:, 0] <= cut_fraction]

    # Apply spatial transformation to the truncated coordinate matrix
    data = transform(data, chord, AoA, dx, dy)

    # Write to Gmsh geometry file
    with open('mainAirfoil.geo', 'w') as file:
        num_points = len(data)

        # Write Points
        for i in range(num_points):
            point_id = 1000 + i + 1
            file.write(
                f'Point({point_id}) = {{{data[i][0]:.6f}, {data[i][1]:.6f}, 0}};\n')

        # --- MODIFICATION 2: Spline Generation ---
        # Generate the aerodynamic curve using Spline instead of Line
        spline_ids = ', '.join([str(1000 + i + 1) for i in range(num_points)])
        file.write(f'\nSpline(1000) = {{{spline_ids}}};\n')

        # --- MODIFICATION 3: Blunt Trailing Edge ---
        # Draw a straight line from the last point back to the first point
        first_point = 1001
        last_point = 1000 + num_points
        file.write(f'Line(1001) = {{{last_point}, {first_point}}};\n')

        # Define the closed Curve Loop for this individual element
        file.write(f'Curve Loop(1000) = {{1000, 1001}};\n')
"""
