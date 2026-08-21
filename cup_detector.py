import config
import cv2
import numpy as np


def detect_cup_circles_color(frame, roi_mask, params):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    crop_result = _crop_to_roi(hsv, roi_mask)
    if crop_result is None:
        return [], None
    cropped_hsv, x_min, y_min = crop_result

    result = []
    combined_mask_vis = np.zeros(cropped_hsv.shape[:2], dtype=np.uint8)

    for color_name, ranges in config.CUP_COLOR_RANGES.items():
        mask = np.zeros(cropped_hsv.shape[:2], dtype=np.uint8)
        for lower, upper in ranges:
            mask |= cv2.inRange(cropped_hsv, np.array(lower), np.array(upper))

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        combined_mask_vis = cv2.bitwise_or(combined_mask_vis, mask)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            area = cv2.contourArea(contour)
            if not (params["min_area"] <= area <= params["max_area"]):
                continue

            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue

            circularity = 4.0 * np.pi * area / (perimeter * perimeter)
            if circularity < params["min_circularity"]:
                continue

            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            cx += x_min
            cy += y_min

            ix, iy = int(cx), int(cy)
            if not (0 <= ix < frame.shape[1] and 0 <= iy < frame.shape[0]):
                continue
            if roi_mask[iy, ix] == 0:
                continue

            result.append((cx, cy, radius))

    debug_vis = cv2.cvtColor(combined_mask_vis, cv2.COLOR_GRAY2BGR)
    return result, debug_vis


def detect_cup_circles_hough(frame, roi_mask):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    crop_result = _crop_to_roi(blurred, roi_mask)
    if crop_result is None:
        return []
    cropped, x_min, y_min = crop_result

    circles = cv2.HoughCircles(
        cropped,
        cv2.HOUGH_GRADIENT,
        dp=config.HOUGH_PARAMS["dp"],
        minDist=config.HOUGH_PARAMS["minDist"],
        param1=config.HOUGH_PARAMS["param1"],
        param2=config.HOUGH_PARAMS["param2"],
        minRadius=config.HOUGH_PARAMS["minRadius"],
        maxRadius=config.HOUGH_PARAMS["maxRadius"],
    )

    if circles is None:
        return []

    circles = np.round(circles[0]).astype(int)
    result = []
    for cx, cy, radius in circles:
        cx += x_min
        cy += y_min
        if not (0 <= cx < frame.shape[1] and 0 <= cy < frame.shape[0]):
            continue
        if roi_mask[cy, cx] == 0:
            continue
        result.append((cx, cy, radius))
    return result


def detect_cup_circles_threshold(frame, roi_mask, params):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    crop_result = _crop_to_roi(gray, roi_mask)
    if crop_result is None:
        return [], None
    cropped, x_min, y_min = crop_result

    _, binary = cv2.threshold(
        cropped, params["brightness_thresh"], 255, cv2.THRESH_BINARY
    )

    kernel = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    debug_vis = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    result = []
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        circularity = (
            4.0 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
        )

        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        accepted = (
            params["min_area"] <= area <= params["max_area"]
            and circularity >= params["min_circularity"]
        )

        color = (0, 255, 0) if accepted else (0, 0, 255)
        cv2.drawContours(debug_vis, [contour], -1, color, 2)
        cv2.putText(
            debug_vis,
            f"a={int(area)} c={circularity:.2f}",
            (int(cx) - 30, int(cy)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
        )

        if not accepted:
            continue

        cx += x_min
        cy += y_min
        ix, iy = int(cx), int(cy)
        if not (0 <= ix < frame.shape[1] and 0 <= iy < frame.shape[0]):
            continue
        if roi_mask[iy, ix] == 0:
            continue

        result.append((cx, cy, radius))

    return result, debug_vis


def detect_cup_circles(frame, roi_mask):
    if config.DETECTION_METHOD == "color":
        params = config.COLOR_PARAMS
        circles, debug_vis = detect_cup_circles_color(frame, roi_mask, params)
        if config.DEBUG and debug_vis is not None:
            cv2.imshow("Debug Color Mask", debug_vis)
        return circles
    elif config.DETECTION_METHOD == "threshold":
        params = config.COLOR_PARAMS
        circles, debug_vis = detect_cup_circles_threshold(
            frame, roi_mask, params
        )
        if config.DEBUG and debug_vis is not None:
            cv2.imshow("Debug Threshold", debug_vis)
        return circles
    elif config.DETECTION_METHOD == "hough":
        return detect_cup_circles_hough(frame, roi_mask)
    else:
        raise ValueError(
            f"Unknown DETECTION_METHOD: {config.DETECTION_METHOD}"
        )


def _crop_to_roi(img, roi_mask):
    ys, xs = np.where(roi_mask > 0)
    if len(xs) == 0:
        return None

    x_min = max(0, int(xs.min()))
    x_max = min(img.shape[1], int(xs.max()) + 1)
    y_min = max(0, int(ys.min()))
    y_max = min(img.shape[0], int(ys.max()) + 1)

    cropped = img[y_min:y_max, x_min:x_max]
    cropped_mask = roi_mask[y_min:y_max, x_min:x_max]
    cropped = cv2.bitwise_and(cropped, cropped, mask=cropped_mask)

    return cropped, x_min, y_min
