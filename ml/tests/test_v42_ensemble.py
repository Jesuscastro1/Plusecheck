import numpy as np

from experiments.v42.ensemble import combine, standardize


def _toy(seed=0):
    g = np.random.default_rng(seed)
    y = np.zeros((6, 208), int)
    y[:, :100] = 1
    return y, g.normal(size=(6, 5, 208))


def test_outer_unit_never_used_for_its_own_normalization():
    y, s = _toy()
    a = standardize(y, s)
    s2 = s.copy()
    s2[2] = s2[2] * 40 + 7  # change only unit 2
    b = standardize(y, s2)
    # Fold 2 statistics come from other units only, so its affine map is unchanged.
    np.testing.assert_allclose(a[2, 0], b[2, 0])
    np.testing.assert_allclose((a[2, 2] - a[2, 2].mean()) * 40, b[2, 2] - b[2, 2].mean())


def test_labels_of_faults_do_not_affect_normalization():
    y, s = _toy(1)
    s2 = s.copy()
    s2[:, :, :100] += 99  # faults only
    np.testing.assert_allclose(
        standardize(y, s)[:, :, :, 100:] - standardize(y, s2)[:, :, :, 100:], 0
    )


def test_combine_shapes():
    y, s = _toy(2)
    out = combine(y, [s, s * 2])
    assert set(out) == {"max", "mean"} and out["max"].shape == (6, 6, 5, 208)
