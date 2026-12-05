
import numpy as np
from linear_regression import LinearRegressionScratch


def numerical_gradient(model, X, y, weights, bias, eps=1e-5):
   
    num_dw = np.zeros_like(weights)

    for i in range(len(weights)):
        w_plus = weights.copy()
        w_minus = weights.copy()
        w_plus[i] += eps
        w_minus[i] -= eps

        cost_plus = model.compute_cost(X, y, w_plus, bias)
        cost_minus = model.compute_cost(X, y, w_minus, bias)
        num_dw[i] = (cost_plus - cost_minus) / (2 * eps)

    cost_plus_b = model.compute_cost(X, y, weights, bias + eps)
    cost_minus_b = model.compute_cost(X, y, weights, bias - eps)
    num_db = (cost_plus_b - cost_minus_b) / (2 * eps)

    return num_dw, num_db


def relative_error(analytical, numerical):
    
    numerator = np.linalg.norm(analytical - numerical)
    denominator = np.linalg.norm(analytical) + np.linalg.norm(numerical) + 1e-12
    return numerator / denominator


def run_gradient_check(X, y, weights=None, bias=None):
    model = LinearRegressionScratch()
    n_features = X.shape[1]

    if weights is None:
        weights = np.random.default_rng(0).normal(size=n_features)
    if bias is None:
        bias = 0.5

    analytical_dw, analytical_db = model.compute_gradients(X, y, weights, bias)
    numerical_dw, numerical_db = numerical_gradient(model, X, y, weights, bias)

    dw_error = relative_error(analytical_dw, numerical_dw)
    db_error = relative_error(np.array([analytical_db]), np.array([numerical_db]))

    return {
        "analytical_dw": analytical_dw,
        "numerical_dw": numerical_dw,
        "dw_relative_error": dw_error,
        "analytical_db": analytical_db,
        "numerical_db": numerical_db,
        "db_relative_error": db_error,
    }


if __name__ == "__main__":
    from data import generate_linear_data

    X, y, _, _ = generate_linear_data(n_samples=100)
    result = run_gradient_check(X, y)

    print("Weight gradient relative error:", result["dw_relative_error"])
    print("Bias gradient relative error:", result["db_relative_error"])

    threshold = 1e-7
    passed = result["dw_relative_error"] < threshold and result["db_relative_error"] < threshold
    print("PASSED" if passed else "FAILED — check analytical gradient derivation")
