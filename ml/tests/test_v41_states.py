import numpy as np

from experiments.v41.states import cluster, condition, rule, windows


def test_changes_and_unknown():
    tone = np.tile(0.1 * np.sin(2 * np.pi * 300 * np.arange(16000) / 16000), 10)
    tone[16000:32000] *= 3
    v = windows(tone)
    assert rule(v)[:3].tolist() == [0, 1, 2]
    assert np.all(rule(windows(np.zeros_like(tone))) == -1)
    bank = np.zeros((50, 7))
    bank[:20, 0] = 10
    queries = np.zeros((2, 7))
    queries[1, 0] = 200
    assert cluster(bank, queries).tolist() == [0, -1]


def test_unrecognized_comparisons_fall_back():
    env = np.arange(213).reshape(213, 1)
    states = np.zeros((213, 10), dtype=int)
    states[0, 1] = -1
    scores, unknown, _, used = condition(states, np.arange(208, 213), env)
    assert scores[0] == 210 and unknown[0] and not used[0]
    assert len(scores) == 208
