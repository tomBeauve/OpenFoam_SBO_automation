from .templates.mainAirfoil import mainAirfoil
from .templates.flap1 import flap1
from .templates.flap2 import flap2
import numpy as np


import numpy as np
# (chord, AoA, dy, dy) (mm, deg, mm, mm)
# mainWing = (200, -4, 200, 100)
# f1 = (120, 7, -30, 20)
# f2 = (60, 15, -12, 10)


def generateWing(main, flap1_data, flap2_data):

    chord_main, AoA_main, dx_main, dy_main = main
    chord_f1, AoA_f1, dx_f1, dy_f1 = flap1_data
    chord_f2, AoA_f2, dx_f2, dy_f2 = flap2_data

    # Main element position
    x_main = dx_main
    y_main = dy_main

    # Flap 1 position
    x_f1 = (
        x_main
        + chord_main * np.cos(np.deg2rad(AoA_main))
        + dx_f1
    )

    y_f1 = (
        y_main
        + chord_main * np.sin(np.deg2rad(AoA_main))
        + dy_f1
    )

    # Flap 2 position
    x_f2 = (
        x_f1
        + chord_f1 * np.cos(np.deg2rad(AoA_f1))
        + dx_f2
    )

    y_f2 = (
        y_f1
        + chord_f1 * np.sin(np.deg2rad(AoA_f1))
        + dy_f2
    )

    # Generate geometries
    mainAirfoil(chord_main, AoA_main, x_main, y_main)
    flap1(chord_f1, AoA_f1, x_f1, y_f1)
    flap2(chord_f2, AoA_f2, x_f2, y_f2)
