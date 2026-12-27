"""Perspective camera with a movable optical centre."""
import numpy as np

from .geometry import unit


class Camera:
    def __init__(self, width, height, center_y, fov=26.0):
        self.size = np.array([width, height], float)
        self.center = np.array([width / 2, center_y], float)
        self.focal = height / 2 / np.tan(np.radians(fov) / 2)
        self.look([0, 0, 9], [0, 0, 0])

    def look(self, eye, target, roll=0.0):
        self.eye = np.asarray(eye, float)
        forward = unit(np.asarray(target, float) - self.eye)
        up = np.array([np.sin(roll), np.cos(roll), 0.0])
        self.right = unit(np.cross(forward, up))
        self.up = np.cross(self.right, forward)
        self.forward = forward
        self.distance = np.linalg.norm(np.asarray(target) - self.eye)

    def view_projection(self, near=0.5, far=40.0):
        view = np.eye(4)
        view[:3, :3] = [self.right, self.up, -self.forward]
        view[:3, 3] = -view[:3, :3] @ self.eye
        w, h = self.size
        proj = np.zeros((4, 4))
        proj[0, 0] = 2 * self.focal / w
        proj[1, 1] = 2 * self.focal / h
        proj[1, 2] = -(1 - 2 * self.center[1] / h)
        proj[2, 2] = (far + near) / (near - far)
        proj[2, 3] = 2 * far * near / (near - far)
        proj[3, 2] = -1
        return proj @ view

    def unproject(self, px, py, depth):
        """World position of a screen pixel at a given depth."""
        x = (np.asarray(px) - self.center[0]) / self.focal * depth
        y = (self.center[1] - np.asarray(py)) / self.focal * depth
        return (self.eye + x[:, None] * self.right
                + y[:, None] * self.up
                + np.broadcast_to(depth, len(x))[:, None] * self.forward)
