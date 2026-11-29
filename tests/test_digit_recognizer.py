from __future__ import annotations

import numpy as np
import pytest

import digit_recognizer as dr


def test_softmax_rows_are_probabilities_and_shift_invariant() -> None:
    z = np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 1000.0]])
    p = dr.softmax(z)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.allclose(p[1], 1 / 3)  # no overflow on huge logits
    assert np.allclose(dr.softmax(z + 50.0), p)


def test_one_hot() -> None:
    assert dr.one_hot(np.array([3, 0]), 4).tolist() == [[0, 0, 0, 1], [1, 0, 0, 0]]


def test_relu_and_its_derivative() -> None:
    z = np.array([-2.0, 0.0, 3.0])
    assert dr.relu(z).tolist() == [0.0, 0.0, 3.0]
    assert dr.relu_derivative(z).tolist() == [0.0, 0.0, 1.0]


def test_backprop_matches_numerical_gradients() -> None:
    """The hand-written backward pass against finite differences of the loss.

    This is the check that the network actually learns by correct
    backpropagation, which is the whole claim of the demo.
    """
    rng = np.random.default_rng(0)
    X = rng.standard_normal((6, 5))
    Y = dr.one_hot(rng.integers(0, 3, size=6), 3)
    net = dr.NeuralNetwork(5, 4, 3, rng=np.random.default_rng(1))
    params = {"W1": net.W1, "b1": net.b1, "W2": net.W2, "b2": net.b2}
    before = {k: v.copy() for k, v in params.items()}

    # backward() applies the step itself, so with a learning rate of 1 the
    # gradient it used is exactly (before - after).
    net.forward(X)
    net.backward(X, Y, learning_rate=1.0)
    analytic = {k: before[k] - getattr(net, k) for k in params}

    def loss(p: dict) -> float:
        probe = dr.NeuralNetwork(5, 4, 3)
        for k, v in p.items():
            setattr(probe, k, v.copy())
        return dr.cross_entropy(probe.forward(X), Y)

    eps = 1e-6
    for name in params:
        numeric = np.zeros_like(before[name])
        for idx in np.ndindex(before[name].shape):
            plus = {k: v.copy() for k, v in before.items()}
            minus = {k: v.copy() for k, v in before.items()}
            plus[name][idx] += eps
            minus[name][idx] -= eps
            numeric[idx] = (loss(plus) - loss(minus)) / (2 * eps)
        assert np.allclose(analytic[name], numeric, atol=1e-6), name


def test_training_is_reproducible_and_reaches_the_readme_accuracy() -> None:
    first = dr.train(log=lambda message: None)
    again = dr.train(log=lambda message: None)
    assert round(first["test_accuracy"] * 360) == 351  # 97.5%, as the README says
    assert again["test_accuracy"] == first["test_accuracy"]


def test_seed_selects_a_reproducible_split_and_initialisation() -> None:
    first = dr.train(epochs=1, log=lambda message: None, seed=43)
    again = dr.train(epochs=1, log=lambda message: None, seed=43)
    default = dr.train(epochs=1, log=lambda message: None)
    assert np.array_equal(first["X_test"], again["X_test"])
    assert np.array_equal(first["net"].W1, again["net"].W1)
    assert not np.array_equal(first["X_test"], default["X_test"])
    assert not np.array_equal(first["net"].W1, default["net"].W1)


def test_cross_entropy_of_a_confident_correct_prediction_is_near_zero() -> None:
    Y = dr.one_hot(np.array([1]), 3)
    assert dr.cross_entropy(np.array([[0.0, 1.0, 0.0]]), Y) == pytest.approx(0.0, abs=1e-8)
