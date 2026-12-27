"""Tests for M2 (Bayes grid filter), the confidence weight model and M3 (Huber localisation).

Synthetic flight: flat ground z = 0, cameras 35 units above it looking straight down.
"""
import numpy as np

from modules.bayes_filter import GridFilter, LLRModel
from modules.camera import PinholeCamera
from modules.fusion import Flight
from modules.io_poses import Pose
from modules.localize import project_to_plane, solve_point

R_DOWN = np.diag([1.0, -1.0, -1.0])        # camera-to-world, optical axis -> world -z
CAM = PinholeCamera.from_fov(512, 512, 50.82)


def make_flight(cams_xy):
    n = np.array([0.0, 0.0, 1.0])
    e1 = np.cross(n, [0, 1, 0.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    poses = {f"t{i:02d}": Pose(R_DOWN, np.array([x, y, 35.0])) for i, (x, y) in enumerate(cams_xy)}
    return Flight("synthetic", poses, n, 0.0, e1, e2, CAM)


def pixel_of(fl, stamp, ground_point):
    p = fl.poses[stamp]
    Xc = (np.asarray(ground_point, float) - p.C) @ p.R_c2w
    return np.array([CAM.fx * Xc[0] / Xc[2] + CAM.cx, CAM.fy * Xc[1] / Xc[2] + CAM.cy])


def const_llr(w=2.0):
    return LLRModel(np.array([0.0, 1.01]), np.array([w]))


def grid(fl, **kw):
    return GridFilter(fl, (np.array([-6.0, -6.0]), np.array([6.0, 6.0])), cell=0.15, rho=kw.pop("rho", 5), beta=kw.pop("beta", 0.0),
                      llr=kw.pop("llr", const_llr()))


def ab_of(fl, P):
    return np.array([P @ fl.e1, P @ fl.e2])


def test_true_person_seen_by_many_views_gives_peak_at_right_place():
    fl = make_flight([(x, y) for x in (-3, 0, 3) for y in (-3, 3)])
    P = np.array([0.5, -0.4, 0.0]); gf = grid(fl, rho=2)       # 2 px gate ~ 0.13 units on the ground
    for s in fl.poses:
        gf.update(s, pixel_of(fl, s, P)[None], np.array([0.5]))
    pk, sc = gf.peaks(min_score=0.0)
    best = pk[sc == sc.max()].mean(0)                           # cells inside the gate tie: use the middle of the plateau
    assert np.linalg.norm(best - ab_of(fl, P)) < 0.15
    assert np.isclose(sc.max(), 2.0 * len(fl.poses))          # raw score = sum of weights over views


def test_false_alarm_seen_once_scores_lower_than_person_seen_by_all():
    fl = make_flight([(x, 0) for x in (-3, -1, 1, 3)])
    P, Q = np.array([0.0, 2.0, 0.0]), np.array([2.0, -2.0, 0.0]); gf = grid(fl)
    for i, s in enumerate(fl.poses):
        uv = [pixel_of(fl, s, P)] + ([pixel_of(fl, s, Q)] if i == 0 else [])
        gf.update(s, np.array(uv), np.full(len(uv), 0.5))
    pk, sc = gf.peaks(min_score=0.0)
    score_at = lambda X: sc[np.argmin(np.linalg.norm(pk - ab_of(fl, X), axis=1))]
    assert score_at(P) > 3 * score_at(Q)


def test_cells_outside_every_image_are_untouched():
    fl = make_flight([(0.0, 0.0)])
    gf = GridFilter(fl, (np.array([-60.0, -60.0]), np.array([60.0, 60.0])), cell=1.0, rho=5, beta=0.5, llr=const_llr())
    gf.update("t00", np.zeros((0, 2)), np.zeros(0))
    # camera at 35 above, half-FOV ~25 deg -> sees ~ +-16.6 on the ground; far cells must stay at 0
    far = np.abs(gf.ab).max(1) > 25
    assert (gf.N[far.reshape(gf.N.shape)] == 0).all() and (gf.L[far.reshape(gf.L.shape)] == 0).all()
    assert gf.N.max() == 1


def test_miss_penalty_lowers_score_of_cells_with_no_detection():
    fl = make_flight([(0.0, 0.0)])
    gf = grid(fl, beta=0.3); gf.update("t00", np.zeros((0, 2)), np.zeros(0))
    seen = gf.N > 0
    assert np.allclose(gf.L[seen], -0.3)


def test_llr_model_gives_higher_weight_to_confident_detections():
    rng = np.random.default_rng(0)
    conf = np.r_[rng.uniform(0.01, 0.05, 2000), rng.uniform(0.6, 1.0, 2000)]
    tp = np.r_[rng.random(2000) < 0.02, rng.random(2000) < 0.95].astype(float)
    m = LLRModel.fit(conf, tp)
    assert m(np.array([0.9]))[0] > 0 > m(np.array([0.02]))[0]


def test_llr_model_ignores_bins_with_too_few_samples():
    conf = np.r_[np.full(500, 0.5), np.full(5, 0.0005)]
    tp = np.r_[np.zeros(500), np.ones(5)]
    m = LLRModel.fit(conf, tp, min_count=30)
    assert m(np.array([0.0005]))[0] == 0.0


def _rays_to(P, cams):
    r = P - cams; return r / np.linalg.norm(r, axis=1, keepdims=True)


def test_multi_ray_solution_recovers_the_common_point():
    P = np.array([0.3, -0.2, 0.0])
    cams = np.array([[x, y, 35.0] for x in (-4, 0, 4) for y in (-4, 4)])
    est = solve_point(cams, _rays_to(P, cams), np.ones(len(cams)), init=np.array([1.0, 1.0, 1.0]))
    assert np.allclose(est, P, atol=1e-6)


def test_huber_resists_one_bad_ray_better_than_least_squares():
    P = np.array([0.3, -0.2, 0.0])
    cams = np.array([[x, y, 35.0] for x in (-4, 0, 4) for y in (-4, 4)] + [[0.0, 0.0, 35.0]])
    r = _rays_to(P, cams)
    bad = _rays_to(P + np.array([4.0, 0.0, 0.0]), cams[-1:])[0]   # last ray points 4 units away from the person
    r[-1] = bad; w = np.ones(len(cams)); init = P + 0.5
    e_l2 = np.linalg.norm(solve_point(cams, r, w, init) - P)
    e_hub = np.linalg.norm(solve_point(cams, r, w, init, delta=0.05) - P)
    assert e_hub < e_l2


def test_project_to_plane_returns_ground_coordinates():
    fl = make_flight([(0.0, 0.0)])
    ab = project_to_plane(fl, np.array([0.3, -0.2, 1.7]))     # 1.7 above the ground: height is dropped
    assert np.allclose(ab, ab_of(fl, np.array([0.3, -0.2, 0.0])))
