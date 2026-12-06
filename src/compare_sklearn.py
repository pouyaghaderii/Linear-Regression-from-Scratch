import numpy as np
from sklearn.linear_model import LinearRegression as SklearnLR

from data import generate_linear_data, train_test_split
from linear_regression import LinearRegressionScratch
from train import mean_squared_error, r2_score


def run_comparison():
    X, y, true_weights, true_bias = generate_linear_data(n_samples=500, noise_std=1.0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_ratio=0.2)

    scratch_model = LinearRegressionScratch(learning_rate=0.05, n_iterations=1000)
    scratch_model.fit(X_train, y_train)
    scratch_pred = scratch_model.predict(X_test)

    sklearn_model = SklearnLR()
    sklearn_model.fit(X_train, y_train)
    sklearn_pred = sklearn_model.predict(X_test)

    return {
        "true_weights": true_weights,
        "true_bias": true_bias,
        "scratch_weights": scratch_model.weights,
        "scratch_bias": scratch_model.bias,
        "scratch_mse": mean_squared_error(y_test, scratch_pred),
        "scratch_r2": r2_score(y_test, scratch_pred),
        "sklearn_weights": sklearn_model.coef_,
        "sklearn_bias": sklearn_model.intercept_,
        "sklearn_mse": mean_squared_error(y_test, sklearn_pred),
        "sklearn_r2": r2_score(y_test, sklearn_pred),
        "weight_difference": np.linalg.norm(scratch_model.weights - sklearn_model.coef_),
    }


if __name__ == "__main__":
    r = run_comparison()

    print("True weights:    ", r["true_weights"])
    print("Scratch weights: ", r["scratch_weights"])
    print("Sklearn weights: ", r["sklearn_weights"])
    print()
    print(f"Scratch  -> MSE: {r['scratch_mse']:.4f}  R^2: {r['scratch_r2']:.4f}")
    print(f"Sklearn  -> MSE: {r['sklearn_mse']:.4f}  R^2: {r['sklearn_r2']:.4f}")
    print()
    print("L2 norm of weight difference (scratch vs sklearn):", r["weight_difference"])
