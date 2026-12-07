import os
import sys

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SklearnLR

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data import generate_linear_data, train_test_split
from gradient_check import run_gradient_check
from linear_regression import LinearRegressionScratch



def test_data_is_reproducible_with_same_seed():
    X1, y1, _, _ = generate_linear_data(seed=7)
    X2, y2, _, _ = generate_linear_data(seed=7)
    assert np.array_equal(X1, X2)
    assert np.array_equal(y1, y2)


def test_train_test_split_sizes_and_no_overlap():
    X, y, _, _ = generate_linear_data(n_samples=100)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_ratio=0.2)
    assert len(X_test) == 20
    assert len(X_train) == 80
    assert len(y_train) == 80 and len(y_test) == 20
   
    train_rows = {tuple(r) for r in X_train}
    test_rows = {tuple(r) for r in X_test}
    assert train_rows.isdisjoint(test_rows)



def test_predict_before_fit_raises():
    model = LinearRegressionScratch()
    with pytest.raises(RuntimeError):
        model.predict(np.zeros((3, 3)))


def test_loss_decreases_monotonically_with_small_learning_rate():
   
    X, y, _, _ = generate_linear_data(n_samples=200)
    model = LinearRegressionScratch(learning_rate=0.01, n_iterations=200)
    model.fit(X, y)
    losses = np.array(model.loss_history)
    assert np.all(np.diff(losses) <= 1e-12)


def test_recovers_true_weights_on_noiseless_data():
 
    X, y, true_w, true_b = generate_linear_data(n_samples=300, noise_std=0.0)
    model = LinearRegressionScratch(learning_rate=0.05, n_iterations=2000)
    model.fit(X, y)
    assert np.allclose(model.weights, true_w, atol=1e-3)
    assert model.bias == pytest.approx(true_b, abs=1e-3)


def test_matches_sklearn_on_noisy_data():
    X, y, _, _ = generate_linear_data(n_samples=500, noise_std=1.0)
    X_train, _, y_train, _ = train_test_split(X, y)

    ours = LinearRegressionScratch(learning_rate=0.05, n_iterations=1000).fit(X_train, y_train)
    theirs = SklearnLR().fit(X_train, y_train)

    assert np.allclose(ours.weights, theirs.coef_, atol=1e-6)
    assert ours.bias == pytest.approx(theirs.intercept_, abs=1e-6)


def test_analytical_gradient_matches_numerical():
    X, y, _, _ = generate_linear_data(n_samples=100)
    result = run_gradient_check(X, y)
    assert result["dw_relative_error"] < 1e-7
    assert result["db_relative_error"] < 1e-7
