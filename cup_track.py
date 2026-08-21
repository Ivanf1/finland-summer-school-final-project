import config
import numpy as np

class CupTrack:
    def __init__(self, world_point, physical_radius):
        self.position = np.asarray(world_point[:2], dtype=np.float64).copy()
        self.radius = float(physical_radius)
        self.seen_frames = 1
        self.missed_frames = 0
        self.confirmed = False

        # Raw (unsmoothed) position, used only to detect real-world motion.
        # Kept separate from self.position, which is EMA-smoothed and would
        # lag behind a real stop by several frames.
        self.last_raw_position = self.position.copy()
        self.stable_frames = 0

    @property
    def is_stable(self):
        return self.stable_frames >= config.STABILITY_REQUIRED_FRAMES

    def update(self, world_point, physical_radius):
        new_raw_position = np.asarray(world_point[:2], dtype=np.float64)

        movement = np.linalg.norm(new_raw_position - self.last_raw_position)
        if movement <= config.STABILITY_MOVEMENT_THRESHOLD:
            self.stable_frames += 1
        else:
            self.stable_frames = 0  # still moving -- reset the streak

        self.last_raw_position = new_raw_position

        self.position = (
            (1.0 - config.CUP_POSITION_ALPHA) * self.position
            + config.CUP_POSITION_ALPHA * new_raw_position
        )
        self.radius = (
            (1.0 - config.CUP_POSITION_ALPHA) * self.radius
            + config.CUP_POSITION_ALPHA * float(physical_radius)
        )
        self.seen_frames += 1
        self.missed_frames = 0
        if self.seen_frames >= config.CUP_CONFIRM_FRAMES:
            self.confirmed = True

    def mark_missed(self):
        self.missed_frames += 1
        self.stable_frames = 0  # a missed frame breaks "currently sitting still"

    def get_settled_snapshot(tracks):
        if not tracks:
            return None
        if not all(track.confirmed and track.is_stable for track in tracks):
            return None
        return [(track.position[0], track.position[1], track.radius) for track in tracks]
