import config
import aruco_detector
import network_client
import cup_track
import cup_detector
import camera_calibration_loader

import cv2
import numpy as np
import time

def make_debug_window():
    cv2.namedWindow("Debug", cv2.WINDOW_NORMAL)

# Number of points used to estimate the physical cup radius.
RADIUS_SAMPLE_POINTS = 16

# =============================================================================
# CAMERA POSE
# =============================================================================
def estimate_camera_pose(frame, detector, K, dist):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    corners, ids, _ = detector.detectMarkers(gray)

    if ids is None:
        return None

    ids = ids.flatten()

    object_points = []
    image_points = []

    for marker_corners, marker_id in zip(corners, ids):
        marker_id = int(marker_id)
        if marker_id not in config.ARUCO_MARKER_WORLD_POINTS:
            continue

        marker_corners = marker_corners.reshape(4, 2)

        world_corners = aruco_detector.get_marker_object_corners(marker_id)

        object_points.extend(world_corners)
        image_points.extend(marker_corners)

    # We need all four markers
    if len(object_points) != 16:
        return None

    object_points = np.asarray(object_points, dtype=np.float64)

    image_points = np.asarray(image_points, dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        K,
        dist,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None

    # Calculate reprojection error
    projected_points, _ = cv2.projectPoints(
        object_points,
        rvec,
        tvec,
        K,
        dist
    )

    projected_points = projected_points.reshape(-1, 2)

    errors = np.linalg.norm(projected_points - image_points, axis=1)

    reprojection_error = float(np.mean(errors))

    # Camera position in world coordinates
    R, _ = cv2.Rodrigues(rvec)

    camera_position = -R.T @ tvec.reshape(3)

    return (R, tvec, camera_position, reprojection_error)

# =============================================================================
# PIXEL -> WORLD
# =============================================================================

def pixel_to_world(
    pixel_xy,
    K,
    dist,
    R,
    camera_center_world,
    plane_height
):
    """
    Back-project a pixel into the world and intersect it with:

        Z = plane_height
    """
    pixel = np.array([[pixel_xy]], dtype=np.float64)

    undistorted = cv2.undistortPoints(pixel, K, dist)

    x_n, y_n = undistorted[0, 0]

    # Ray in camera coordinates
    ray_dir_cam = np.array([ x_n, y_n, 1.0 ])

    # Camera -> world
    ray_dir_world = R.T @ ray_dir_cam

    ray_dir_world /= np.linalg.norm(ray_dir_world)

    # Avoid rays parallel to plane
    if abs(ray_dir_world[2]) < 1e-9:
        return None

    # Intersection:
    #
    # camera_position + s * ray = world_point
    #
    # world_point.z = plane_height

    s = (plane_height - camera_center_world[2]) / ray_dir_world[2]
    if s <= 0:
        return None

    world_point = (camera_center_world + s * ray_dir_world)

    return world_point


# =============================================================================
# PHYSICAL CUP RADIUS ESTIMATION
# =============================================================================

def estimate_physical_radius(
    cx,
    cy,
    image_radius,
    K,
    dist,
    R,
    camera_center_world,
    plane_height
):
    """
    Estimate the physical radius represented by a detected image circle.

    The center and several points around the detected image circle are
    projected onto the known cup-rim plane.

    The physical distance from the center to each projected point is
    calculated in world coordinates.

    Returns:
        estimated radius in meters
        or None
    """
    center_world = pixel_to_world(
        (cx, cy),
        K,
        dist,
        R,
        camera_center_world,
        plane_height
    )

    if center_world is None:
        return None

    radii = []

    for i in range(RADIUS_SAMPLE_POINTS):
        angle = (
            2.0 *
            np.pi *
            i /
            RADIUS_SAMPLE_POINTS
        )

        px = cx + image_radius * np.cos(angle)
        py = cy + image_radius * np.sin(angle)

        point_world = pixel_to_world(
            (px, py),
            K,
            dist,
            R,
            camera_center_world,
            plane_height
        )

        if point_world is None:
            continue

        physical_radius = np.linalg.norm(point_world[:2] - center_world[:2])

        radii.append(physical_radius)

    if len(radii) < 4:
        return None

    # Median is more robust than mean against one or two bad samples.
    return float(np.median(radii))

# =============================================================================
# CUP ROI
# =============================================================================

def get_workspace_roi(frame_shape, R, tvec, K, dist):
    """Project the workspace plus margin into the image."""
    h = config.ROI_HALF_HEIGHT
    w = config.ROI_HALF_WIDTH
    z = config.CUP_HEIGHT
    # z = 0

    world_corners = np.array([
        [-w,  h, z], [w, h, z], [w, -h, z], [-w, -h, z]
    ], dtype=np.float64)

    rvec, _ = cv2.Rodrigues(R)
    image_corners, _ = cv2.projectPoints(
        world_corners, rvec, tvec, K, dist
    )
    image_corners = np.round(image_corners.reshape(-1, 2)).astype(np.int32)

    height, width = frame_shape[:2]
    image_corners[:, 0] = np.clip(image_corners[:, 0], 0, width - 1)
    image_corners[:, 1] = np.clip(image_corners[:, 1], 0, height - 1)

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, image_corners, 255)
    return mask, image_corners

def get_settled_snapshot(tracks):
    """Return [(x, y, radius), ...] for every tracked cup, but only once
    every currently tracked cup is both confirmed and motion-stable.
    Returns None while anything is still moving or unconfirmed."""
    if not tracks:
        return None
    if not all(track.confirmed and track.is_stable for track in tracks):
        return None
    return [(track.position[0], track.position[1], track.radius) for track in tracks]


def update_cup_tracks(tracks, detections):
    """Associate detections with persistent stationary cup positions."""
    if not tracks:
        for detection in detections:
            tracks.append(cup_track.CupTrack(detection["world_point"], detection["radius"]))
        return

    candidates = []
    for ti, track in enumerate(tracks):
        for di, detection in enumerate(detections):
            distance = np.linalg.norm(track.position - detection["world_point"][:2])
            if distance <= config.CUP_MATCH_DISTANCE:
                candidates.append((distance, ti, di))

    candidates.sort(key=lambda x: x[0])
    matched_tracks = set()
    matched_detections = set()

    for _, ti, di in candidates:
        if ti in matched_tracks or di in matched_detections:
            continue
        detection = detections[di]
        tracks[ti].update(detection["world_point"], detection["radius"])
        matched_tracks.add(ti)
        matched_detections.add(di)

    for ti, track in enumerate(tracks):
        if ti not in matched_tracks:
            track.mark_missed()

    for di, detection in enumerate(detections):
        if di not in matched_detections:
            tracks.append(cup_track.CupTrack(detection["world_point"], detection["radius"]))

    tracks[:] = [
        track for track in tracks
        if track.missed_frames <= config.CUP_MAX_MISSED_FRAMES
    ]


def draw_tracked_cups(frame, tracks, R, tvec, K, dist):
    """Draw confirmed persistent cup positions."""
    rvec, _ = cv2.Rodrigues(R)

    for index, track in enumerate(tracks):
        if not track.confirmed:
            continue

        world_point = np.array(
            [[track.position[0], track.position[1], config.CUP_HEIGHT]],
            dtype=np.float64
        )
        projected, _ = cv2.projectPoints(world_point, rvec, tvec, K, dist)
        px, py = np.round(projected[0, 0]).astype(int)

        edge_world = np.array(
            [[track.position[0] + track.radius, track.position[1], config.CUP_HEIGHT]],
            dtype=np.float64
        )
        edge_projected, _ = cv2.projectPoints(edge_world, rvec, tvec, K, dist)
        ex, ey = np.round(edge_projected[0, 0]).astype(int)
        image_radius = max(5, int(np.hypot(ex - px, ey - py)))

        # cup perimeter
        cv2.circle(frame, (px, py), image_radius, (0, 255, 0), 2)
        # cup center
        cv2.circle(frame, (px, py), 4, (0, 0, 255), -1)

        label = (
            f"Cup {index + 1}: X={track.position[0]:.3f} "
            f"Y={track.position[1]:.3f} R={track.radius * 1000:.1f}mm"
        )
        cv2.putText(
            frame, label, (px - 100, py - image_radius - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1
        )

def main():
    network_client.start_network()
    K, dist = camera_calibration_loader.load_calibration()
    detector = aruco_detector.make_aruco_detector()
    cap = cv2.VideoCapture(config.CAMERA_DEVICE)

    if not cap.isOpened():
        raise RuntimeError( f"Could not open camera {config.CAMERA_DEVICE}")
    
    # cap.set(cv2.CAP_PROP_XI_FRAMERATE, 10)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print()
    print("Camera opened.")
    print()
    print("Waiting for all four ArUco markers...")
    print()

    camera_pose = None
    while camera_pose is None:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame.")
            continue

        camera_pose = estimate_camera_pose(frame, detector, K, dist)

        cv2.imshow("Camera Pose Initialization", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            return

    (R, t, camera_center_world, reprojection_error) = camera_pose

    print()
    print("==========================================")
    print("CAMERA POSE INITIALIZED")
    print("==========================================")
    print(
        f"Camera position (world): "
        f"X={camera_center_world[0]:.4f} "
        f"Y={camera_center_world[1]:.4f} "
        f"Z={camera_center_world[2]:.4f}"
    )
    print( f"Reprojection error: " f"{reprojection_error:.3f} pixels")
    print()

    if reprojection_error > 2.0:
        print( "WARNING: Reprojection error is high.")
        print( "Check marker coordinates, marker size and camera calibration.")
    else:
        print( "Pose looks good.")

    print()
    print( "Press Q to quit.")
    print()

    cv2.destroyWindow("Camera Pose Initialization")

    # -------------------------------------------------------------------------
    # Build the workspace ROI once. The camera pose is fixed.
    # -------------------------------------------------------------------------
    roi_mask, roi_polygon = get_workspace_roi( frame.shape, R, t, K, dist)

    # print( f"Workspace ROI:  + {ROI_MARGIN * 100:.0f} cm margin.")

    cup_tracks = []

    # =========================================================================
    # MAIN DETECTION LOOP
    # =========================================================================

    if config.DEBUG:
        make_debug_window()

    DISPLAY_EVERY_N_FRAMES = 3   # process every frame, but only render every 3rd
    frame_count = 0

    next_sample = time.monotonic()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame.")
            break

        next_sample += config.SEND_INTERVAL
        circles = cup_detector.detect_cup_circles(frame, roi_mask)
        print(f"Found {len(circles)} raw circles")
        detections = []

        for cx, cy, image_radius in circles:
            ix = int(np.clip(cx, 0, frame.shape[1] - 1))
            iy = int(np.clip(cy, 0, frame.shape[0] - 1))
            if roi_mask[iy, ix] == 0:
                continue

            physical_radius = estimate_physical_radius(
                cx, cy, image_radius, K, dist, R,
                camera_center_world, config.CUP_HEIGHT
            )
            if physical_radius is None:
                continue

            print(f" candidate at ({cx},{cy}) -> radius {physical_radius*1000:.1f} mm")

            world_point = pixel_to_world((cx, cy), K, dist, R, camera_center_world, config.CUP_HEIGHT)
            if world_point is None:
                continue
            print(f"  world position: X={world_point[0]:.4f} m  Y={world_point[1]:.4f} m  Z={world_point[2]:.4f} m")

            detections.append({
                "world_point": world_point,
                "radius": physical_radius,
            })

        # Keep cups persistent when detector misses them temporarily.
        update_cup_tracks(cup_tracks, detections)

        snapshot = get_settled_snapshot(cup_tracks)
        is_settled_now = snapshot is not None

        if is_settled_now and not was_settled:
            print()
            print("=== CUPS SETTLED ===")
            for i, (x, y, r) in enumerate(snapshot):
                print(f"  Cup {i + 1}: X={x:.4f}  Y={y:.4f}  R={r * 1000:.1f} mm")
            print("=====================")

        was_settled = is_settled_now

        # Draw the workspace boundary and persistent cup positions.
        cv2.polylines(frame, [roi_polygon], True, (255, 255, 0), 2)

        draw_tracked_cups(frame, cup_tracks, R, t, K, dist)

        confirmed_count = sum(1 for track in cup_tracks if track.confirmed)
        cv2.putText(
            frame,
            f"Confirmed cups: {confirmed_count}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        frame_count += 1
        if frame_count % DISPLAY_EVERY_N_FRAMES == 0:
            # small = cv2.resize(frame, None, fx=0.5, fy=0.5)  # halve the bytes sent over X11
            # cv2.imshow("Cup Localization", small)
            cv2.imshow("Cup Localization", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

        delay = max(0, next_sample - time.monotonic())
        if delay > 0:
            cups_data = []
            for track in cup_tracks:
                if track.confirmed:
                    cups_data.append({
                        "x": round(float(track.position[0]), 3),
                        "y": round(float(track.position[1]), 3),
                        "z": round(float(config.CUP_HEIGHT), 3)
                    })

            network_client.send_cups_data(cups=cups_data, agv_stable=True)

    network_client.stop_network()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
