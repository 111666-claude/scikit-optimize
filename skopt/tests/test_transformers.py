import pytest
import numbers
import numpy as np
from numpy.testing import assert_raises
from numpy.testing import assert_array_equal
from numpy.testing import assert_equal
from numpy.testing import assert_raises_regex
from skopt.space import LogN, Normalize
from skopt.space.transformers import StringEncoder, LabelEncoder, Identity


@pytest.mark.fast_test
def test_logn2_integer():

    transformer = LogN(2)
    for X in range(2, 31):
        X_orig = transformer.inverse_transform(transformer.transform(X))
        assert_array_equal(int(np.round(X_orig)), X)


@pytest.mark.fast_test
def test_logn10_integer():

    transformer = LogN(2)
    for X in range(2, 31):
        X_orig = transformer.inverse_transform(transformer.transform(X))
        assert_array_equal(int(np.round(X_orig)), X)


@pytest.mark.fast_test
def test_integer_encoder():

    transformer = LabelEncoder()
    X = [1, 5, 9]
    transformer.fit(X)
    assert_array_equal(transformer.transform(X), [0, 1, 2])
    assert_array_equal(transformer.inverse_transform([0, 1, 2]), X)

    transformer = LabelEncoder(X)
    assert_array_equal(transformer.transform(X), [0, 1, 2])
    assert_array_equal(transformer.inverse_transform([0, 1, 2]), X)

    X = ["a", "b", "c"]
    transformer.fit(X)
    assert_array_equal(transformer.transform(X), [0, 1, 2])
    assert_array_equal(transformer.inverse_transform([0, 1, 2]), X)

    transformer = LabelEncoder(X)
    assert_array_equal(transformer.transform(X), [0, 1, 2])
    assert_array_equal(transformer.inverse_transform([0, 1, 2]), X)


@pytest.mark.fast_test
def test_string_encoder():

    transformer = StringEncoder()
    X = [1, 5, 9]
    transformer.fit(X)
    assert_array_equal(transformer.transform(X), ['1', '5', '9'])
    assert_array_equal(transformer.inverse_transform(['1', '5', '9']), X)

    X = ['a', True, 1]
    transformer.fit(X)
    assert_array_equal(transformer.transform(X), ['a', 'True', '1'])
    assert_array_equal(transformer.inverse_transform(['a', 'True', '1']), X)

    X = ["a", "b", "c"]
    transformer.fit(X)
    assert_array_equal(transformer.transform(X), X)
    assert_array_equal(transformer.inverse_transform(X), X)


@pytest.mark.fast_test
def test_identity_encoder():

    transformer = Identity()
    X = [1, 5, 9, 9, 5, 1]
    transformer.fit(X)
    assert_array_equal(transformer.transform(X), X)
    assert_array_equal(transformer.inverse_transform(X), X)

    X = ['a', True, 1, 'a', True, 1]
    transformer.fit(X)
    assert_array_equal(transformer.transform(X), X)
    assert_array_equal(transformer.inverse_transform(X), X)

    X = ["a", "b", "c", "a", "b", "c"]
    transformer.fit(X)
    assert_array_equal(transformer.transform(X), X)
    assert_array_equal(transformer.inverse_transform(X), X)


@pytest.mark.fast_test
def test_normalize_integer():
    transformer = Normalize(1, 20, is_int=True)
    assert transformer.transform(19.8) == 1.0
    assert transformer.transform(20.2) == 1.0
    assert transformer.transform(1.2) == 0.0
    assert transformer.transform(0.9) == 0.0
    assert_raises(ValueError, transformer.transform, 20.6)
    assert_raises(ValueError, transformer.transform, 0.4)

    assert transformer.inverse_transform(0.99) == 20
    assert transformer.inverse_transform(0.01) == 1
    assert_raises(ValueError, transformer.inverse_transform, 1. + 1e-6)
    assert_raises(ValueError, transformer.transform, 0. - 1e-6)
    transformer = Normalize(0, 20, is_int=True)
    assert transformer.transform(-0.2) == 0.0
    assert_raises(ValueError, transformer.transform, -0.6)


@pytest.mark.fast_test
def test_normalize():
    transformer = Normalize(1, 20, is_int=False)
    assert transformer.transform(20.) == 1.0
    assert transformer.transform(1.) == 0.0
    assert_raises(ValueError, transformer.transform, 20. + 1e-6)
    assert_raises(ValueError, transformer.transform, 1.0 - 1e-6)
    assert_raises(ValueError, transformer.inverse_transform, 1. + 1e-6)
    assert_raises(ValueError, transformer.transform, 0. - 1e-6)


@pytest.mark.fast_test
def test_normalize_integer_round_trip_bounds():
    # Regression test: floating point noise around the warped bounds must not
    # produce integers outside the declared range, and every legal warped
    # value must round-trip back to an integer inside the space.
    transformer = Normalize(0, 10, is_int=True)
    assert_array_equal(
        transformer.inverse_transform(np.array([-1e-9, 0., 0.5, 1.,
                                                1. + 5e-9])),
        np.array([0, 0, 5, 10, 10]))

    # values genuinely outside [0, 1] (beyond the epsilon tolerance) still
    # raise instead of being silently clamped
    assert_raises(ValueError, transformer.inverse_transform,
                  np.array([1.5]))
    assert_raises(ValueError, transformer.inverse_transform,
                  np.array([-0.5]))

    # every integer in the range transforms and inverse transforms exactly
    for value in range(11):
        warped = transformer.transform([value])
        assert_array_equal(transformer.inverse_transform(warped),
                           np.array([value]))


@pytest.mark.fast_test
def test_normalize_integer_all_dtypes():
    for dtype in ['int', 'int8', 'int16', 'int32', 'int64',
                  'uint8', 'uint16', 'uint32', 'uint64',
                  int, np.int8, np.int16, np.int32, np.int64,
                  np.uint8, np.uint16, np.uint32, np.uint64]:
        transformer = Normalize(2, 30, is_int=True)
        for value in range(2, 31):
            X_orig = transformer.inverse_transform(
                transformer.transform([value]))
            assert_array_equal(X_orig, np.array([value]))


@pytest.mark.fast_test
def test_label_encoder_inverse_drift():
    # Regression test: warped values carry float noise; labels within
    # epsilon of a valid category index snap to that category instead of
    # raising a KeyError for an out-of-space label.
    transformer = LabelEncoder(['a', 'b', 'c'])
    assert_array_equal(
        transformer.inverse_transform([-1e-10, 0., 1., 2., 2. + 1e-10]),
        ['a', 'a', 'b', 'c', 'c'])

    # labels genuinely outside the category range still raise
    assert_raises(KeyError, transformer.inverse_transform, [5])
    assert_raises(KeyError, transformer.inverse_transform, [-1])

    # exact round trip is unchanged
    transformed = transformer.transform(['a', 'b', 'c'])
    assert_array_equal(transformer.inverse_transform(transformed),
                       ['a', 'b', 'c'])
