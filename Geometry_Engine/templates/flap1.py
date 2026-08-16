import numpy as np
import pandas as pd
from pathlib import Path


ENGINE_DIR = Path(__file__).resolve().parent
csv_path = ENGINE_DIR / "airfoils" / "naca6412.csv"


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


def flap1(chord, AoA, dx, dy):
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    data[:, 1] = - data[:, 1]

    data = transform(data, chord, AoA, dx, dy)
    output_path = ENGINE_DIR / "flap1.geo"
    file = open(output_path, 'w')

    for i in range(len(data)):
        point = f'Point({str(2000+i+1)}) = '
        coord = f'{{{data[i][0]}, {data[i][1]}, 0}}; \n'
        file.write(point + coord)

    line = 'Line(2000) = {'

    for i in range(len(data)):
        if i == len(data) - 1:
            line = line + str(2000+i+1) + ', 2001};'
        else:
            line = line + str(2000 + i+1) + ', '

    file.write(line)
    file.close()
