"""Project simulator world positions (metres) into the rendered image."""
import numpy as np


def _rotation(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def project(pose, points, width, height):
    """pose = quaternion xyzw, position xyz, vertical field of view in degrees. Returns pixels, NaN if behind."""
    pose = np.asarray(pose, float)
    cam = (np.asarray(points, float) - pose[4:7]) @ _rotation(pose[:4])
    depth = -cam[:, 2]
    depth = np.where(depth > 0.1, depth, np.nan)
    f = height / 2 / np.tan(np.radians(pose[7]) / 2)
    return np.stack([width / 2 + f * cam[:, 0] / depth, height / 2 - f * cam[:, 1] / depth], 1)


def player_boxes(pose, feet, width, height, tall=1.85, wide=0.75):
    """Boxes x0,y0,x1,y1 around players standing at `feet` (metres on the pitch)."""
    feet = np.asarray(feet, float)
    low = project(pose, np.c_[feet, np.zeros(len(feet))], width, height)
    top = project(pose, np.c_[feet, np.full(len(feet), tall)], width, height)
    half = (low[:, 1] - top[:, 1]) * wide / tall / 2
    mid = (low[:, 0] + top[:, 0]) / 2
    return np.stack([mid - half, top[:, 1], mid + half, low[:, 1] + 0.08 * (low[:, 1] - top[:, 1])], 1)


def ray(pose, pixels, width, height):
    """The direction (k, 3) in which the camera sees a pixel. The other way round from project."""
    pixels, pose = np.asarray(pixels, float), np.asarray(pose, float)
    f = height / 2 / np.tan(np.radians(pose[7]) / 2)
    d = np.stack([(pixels[:, 0] - width / 2) / f, (height / 2 - pixels[:, 1]) / f, np.full(len(pixels), -1.0)], 1)
    return d @ _rotation(pose[:4]).T
