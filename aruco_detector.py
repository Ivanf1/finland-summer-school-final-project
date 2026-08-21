import config

import cv2
import numpy as np

ARUCO_DICT = cv2.aruco.DICT_4X4_50

def make_aruco_detector():
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    return detector

def get_marker_object_corners(marker_id):
    """
    Return the 4 world-space corners of an ArUco marker.

    OpenCV corner order:
        0: top-left
        1: top-right
        2: bottom-right
        3: bottom-left
    """
    cx, cy, cz = config.ARUCO_MARKER_WORLD_POINTS[marker_id]
    half = config.ARUCO_MARKER_SIZE / 2.0

    return np.array([
        [cx - half, cy + half, cz],
        [cx + half, cy + half, cz],
        [cx + half, cy - half, cz],
        [cx - half, cy - half, cz],
    ], dtype=np.float64)