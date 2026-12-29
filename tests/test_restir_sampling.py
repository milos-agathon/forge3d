"""CPU light sampling must agree with the uncached NumPy distribution."""
from types import SimpleNamespace

import numpy as np
import pytest

from forge3d import lighting


@pytest.fixture
def sampler(monkeypatch):
    monkeypatch.setattr(lighting, "get_native_module", lambda: None)
    with pytest.warns(UserWarning, match="experimental"):
        result = lighting.RestirDI()
    for weight in (0.25, 0.0, 0.75):
        result.add_light((0, 0, 1), 1.0, weight=weight)
    return result


def test_repeated_draws_reuse_only_the_current_weights(sampler, monkeypatch):
    calls = []
    cumsum = np.cumsum

    def counted(weights):
        calls.append(len(weights))
        return cumsum(weights)

    monkeypatch.setattr(np, "cumsum", counted)
    for _ in range(10):
        assert sampler.sample_light(.25, .5) == (0, .25)
        assert sampler.sample_light(.26, .5) == (2, .75)
    assert calls == [3]

    sampler.add_light((1, 0, 0), 1.0, weight=1.0)
    assert sampler.sample_light(.6, 0) == (3, .5)
    sampler.set_lights(sampler.lights, [0, 1, 0, 0])
    assert sampler.sample_light(.6, 0) == (1, 1.)
    assert sampler.sample_light(1., 0) == (1, 1.)
    sampler.set_lights(sampler.lights)
    assert sampler.sample_light(.6, 0) == (2, .25)
    assert sampler.sample_light(0, 0) == (0, .25)
    assert calls == [3, 4, 4, 4]

    sampler.clear_lights()
    assert sampler.sample_light(.6, 0) is None
    sampler.add_light((1, 1, 1), 1., weight=0.)
    assert sampler.sample_light(.6, 0) is None
    sampler.add_light((1, 1, 1), 1., weight=2.)
    assert sampler.sample_light(.6, 0) == (1, 1.)


def test_changes_through_caller_array_remain_visible(sampler):
    weights = np.array([3, 0, 1, 0, 0, 0], np.float32)
    assert sampler.sample_light(.5, 0) == (2, .75)
    sampler.set_lights(sampler.lights, weights[::2])
    assert sampler.sample_light(.5, 0) == (0, .75)
    weights[::2] = [0, 0, 8]
    assert sampler.sample_light(.5, 0) == (2, 1.)
    weights[:] = 0
    assert sampler.sample_light(.5, 0) is None


def test_exact_boundaries_and_result_types(sampler):
    weights = [0., .1, .2, .3, .4]
    sampler.set_lights([sampler.lights[0]] * len(weights), weights)
    values = np.asarray(weights, dtype=np.float32)
    total = np.sum(values)
    cdf = np.cumsum(values) / total
    for value in cdf:
        for u in (value, float(value), np.nextafter(float(value), -np.inf),
                  np.nextafter(float(value), np.inf)):
            index = min(np.searchsorted(cdf, u), len(values) - 1)
            actual, pdf = sampler.sample_light(u, 0.)
            assert type(actual) is type(index) and actual == index
            assert type(pdf) is type(values[index] / total) and pdf == values[index] / total


def test_weight_normalization_respects_numpy_error_policy(sampler):
    sampler.set_lights(sampler.lights, [1.e-40, 3., 0.])
    with np.errstate(under="ignore"):
        assert sampler.sample_light(.9, 0) == (1, 1.)
    with np.errstate(under="raise"), pytest.raises(FloatingPointError):
        sampler.sample_light(.9, 0)


def test_native_sampler_retains_precedence(monkeypatch):
    handle = object()
    native = SimpleNamespace(
        create_restir_di=lambda **kw: handle,
        restir_sample_light=lambda obj, u, v: (obj, u, v),
    )
    monkeypatch.setattr(lighting, "get_native_module", lambda: native)
    obj = lighting.RestirDI()
    obj.add_light((0, 0, 1), 1.)
    assert obj.sample_light(.2, .7) == (handle, .2, .7)
