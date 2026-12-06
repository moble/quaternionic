import warnings
import copy
import pickle
import numpy as np
import quaternionic
import pytest


def np_copy(q):
    return np.copy(q)

def np_array_copy(q):
    return np.array(q, copy=True)

def np_array_copy_subok(q):
    return np.array(q, copy=True, subok=True)

def ndarray_copy(q):
    return q.copy()

def pickle_roundtrip(q):
    return pickle.loads(pickle.dumps(q))

def copy_copy(q):
    return copy.copy(q)

def copy_deepcopy(q):
    return copy.deepcopy(q)

# Note that np.copy and np.array(..., copy=True) return ndarray's, and thus lose information
copy_xfail = lambda f: pytest.param(f, marks=pytest.mark.xfail(reason="Unexpected numpy defaults"))

@pytest.mark.parametrize("copier", [
    copy_xfail(np_copy), copy_xfail(np_array_copy), np_array_copy_subok,
    ndarray_copy, pickle_roundtrip, copy_copy, copy_deepcopy
])
def test_modes_copying_and_pickling(copier):
    q = quaternionic.array(np.random.normal(size=(17, 4)))
    c = copier(q)
    assert q is not c
    assert isinstance(c, type(q))
    assert np.array_equal(c, q)


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_pickle_protocols(protocol):
    q = quaternionic.array(np.random.normal(size=(3, 5, 4)))
    for p in [q, q[1], q[:, ::2], q[0, 0]]:
        c = pickle.loads(pickle.dumps(p, protocol=protocol))
        assert type(c) is quaternionic.array
        assert c.shape == p.shape
        assert np.array_equal(c, p)


def _inverse(q):
    return q.inverse


def test_multiprocessing_pool():
    import multiprocessing

    q = quaternionic.array.from_rotation_vector(np.random.normal(size=(2, 3)))
    with multiprocessing.get_context("spawn").Pool(processes=1) as pool:
        results = pool.map(_inverse, list(q))
    for qi, ri in zip(q, results):
        assert type(ri) is quaternionic.array
        assert np.allclose(ri, qi.inverse)
