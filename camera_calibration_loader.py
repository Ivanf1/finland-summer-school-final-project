import config

import os
import numpy as np

def load_calibration():
    """Load camera matrix K and distortion coefficients."""

    if not os.path.exists(config.CALIBRATION_FILE):
        raise FileNotFoundError(f"Calibration file not found: {config.CALIBRATION_FILE}")

    data = np.load(config.CALIBRATION_FILE)

    if "K" not in data or "dist" not in data:
        raise ValueError(f"{config.CALIBRATION_FILE} must contain arrays named 'K' and 'dist'")

    K = data["K"]
    dist = data["dist"]

    print("Camera calibration loaded.")
    if config.DEBUG:
        print("K:")
        print(K)
        print("dist:")
        print(dist)

    return K, dist