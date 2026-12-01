from neax import schedules as S


def test_cifar100_online_steps_are_3950():
    assert S.total_online_steps([5000] * 10, 64, [5] * 10) == 3950
    # irregular 5/15 stream: same number of steps (as stated in the paper)
    sizes = [2500, 7500] * 5
    assert S.total_online_steps(sizes, 64, [5] * 10) == 3950


def test_grid():
    g = S.checkpoint_grid(3950, 200, 50)
    assert g[0] == 250 and g[-1] == 3900 and len(g) == 74
    assert all(s % 50 == 0 for s in g)
    assert S.checkpoint_grid(3950, 199, 50)[0] == 200


def test_evenly_spaced_is_25_50_75_percent():
    steps = S.evenly_spaced(3950, 3, 200, 50)
    assert steps == [1000, 2000, 3000]
    for s, f in zip(steps, (0.25, 0.5, 0.75)):
        assert f * 3950 <= s < f * 3950 + 50          # ceil to the next checkpoint
    assert len(set(steps)) == 3


def test_evenly_spaced_many_and_distinct():
    steps = S.evenly_spaced(3950, 8, 200, 50)
    assert len(steps) == len(set(steps)) == 8 and steps == sorted(steps)


def test_zero_count_and_short_streams():
    assert S.evenly_spaced(3950, 0, 200, 50) == []
    assert S.random_steps(3950, 0, 200, 50, 0) == []
    assert S.evenly_spaced(240, 3, 200, 50) == []


def test_too_many_expansions_raises():
    try:
        S.evenly_spaced(400, 10, 200, 50)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_random_steps_reproducible_distinct_in_grid():
    a = S.random_steps(3950, 5, 200, 50, seed=3)
    b = S.random_steps(3950, 5, 200, 50, seed=3)
    c = S.random_steps(3950, 5, 200, 50, seed=4)
    assert a == b and a != c
    assert len(set(a)) == 5 and set(a) <= set(S.checkpoint_grid(3950, 200, 50))
