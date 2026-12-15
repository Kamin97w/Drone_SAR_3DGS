import numpy as np

from modules.camera import PinholeCamera
from modules.geometry import fit_plane, intersect_plane, pixels_to_ground

R_DOWN = np.diag([1.0, -1.0, -1.0])
C_DRONE = np.array([0.0, 0.0, 35.0])
UP = np.array([0.0, 0.0, 1.0])


def test_center_pixel_hits_ground_below_drone():
    cam = PinholeCamera.from_fov(512, 512, 50.82)
    p, ok = pixels_to_ground(cam, R_DOWN, C_DRONE, np.array([[cam.cx, cam.cy]]), UP, 0.0)
    assert ok[0] and np.allclose(p[0], [0, 0, 0], atol=1e-9)


def test_ray_pointing_up_is_invalid():
    o = np.array([[0.0, 0.0, 35.0]])
    d = np.array([[0.0, 0.0, 1.0]])
    p, ok = intersect_plane(o, d, UP, 0.0)
    assert not ok[0] and np.isnan(p).all()


def test_parallel_ray_is_invalid():
    p, ok = intersect_plane(np.array([[0.0, 0, 5]]), np.array([[1.0, 0, 0]]), UP, 0.0)
    assert not ok[0]


def test_tilted_plane():
    n = np.array([0.0, 0.2, 1.0]) / np.linalg.norm([0.0, 0.2, 1.0])
    p, ok = intersect_plane(np.array([[0.0, 0.0, 10.0]]), np.array([[0.0, 0.0, -1.0]]), n, 0.0)
    assert ok[0] and np.isclose(n @ p[0], 0.0)


def test_fit_plane_ignores_outliers():
    rng = np.random.default_rng(0)
    xy = rng.uniform(-10, 10, (500, 2))
    pts = np.c_[xy, 0.1 * xy[:, 0] + 3 + rng.normal(0, 0.01, 500)]
    pts[:20, 2] += 40  # canopy-like outliers
    n, d = fit_plane(pts, thresh=0.05)
    assert abs(n[2]) > 0.99 and abs(n @ pts[100] - d) < 0.05
