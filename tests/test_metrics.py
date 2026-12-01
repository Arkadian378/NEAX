import numpy as np

from neax.metrics import compute_cl_metrics, params_stepweighted_mean


def test_perfect_no_forgetting():
    R = np.array([[0.9, 0.0, 0.0], [0.9, 0.8, 0.0], [0.9, 0.8, 0.7]])
    m = compute_cl_metrics(R)
    assert abs(m["average_accuracy"] - np.mean([0.9, 0.85, 0.8])) < 1e-12
    assert abs(m["final_accuracy"] - 0.8) < 1e-12
    assert m["forgetting"] == 0.0 and abs(m["bwt"]) < 1e-12


def test_forgetting_is_clamped_per_task():
    # task 0: 0.5 -> 0.9 (improves), task 1: 0.8 -> 0.4 (forgets)
    R = np.array([[0.5, 0.0, 0.0], [0.7, 0.8, 0.0], [0.9, 0.4, 0.6]])
    m = compute_cl_metrics(R)
    assert abs(m["forgetting"] - (0.0 + 0.4) / 2) < 1e-12                  # improvement counts as 0, not -0.4
    assert abs(m["bwt"] - ((0.9 - 0.5) + (0.4 - 0.8)) / 2) < 1e-12


def test_class_weighted_metrics():
    R = np.array([[0.8, 0.0], [0.4, 0.6]])
    m = compute_cl_metrics(R, class_counts=[5, 15])
    assert abs(m["class_weighted_final_accuracy"] - (5 * 0.4 + 15 * 0.6) / 20) < 1e-12
    assert abs(m["class_weighted_average_accuracy"] - np.mean([0.8, (5 * 0.4 + 15 * 0.6) / 20])) < 1e-12


def test_single_experience():
    m = compute_cl_metrics([[0.7]])
    assert m["forgetting"] == 0.0 and m["final_accuracy"] == 0.7


def test_stepweighted_params():
    events = [{"step": 10, "params_after": 150}, {"step": 30, "params_after": 200}]
    # 100 params for 10 steps, 150 for 20, 200 for 20 -> (1000 + 3000 + 4000)/50
    assert abs(params_stepweighted_mean(100, events, 50) - 160.0) < 1e-9
    assert params_stepweighted_mean(100, [], 50) == 100.0


def test_stepweighted_params_rejects_bad_events():
    try:
        params_stepweighted_mean(100, [{"step": 99, "params_after": 1}], 50)
    except ValueError:
        return
    raise AssertionError
