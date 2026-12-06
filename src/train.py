
import numpy as np
from data import generate_linear_data, train_test_split
from linear_regression import LinearRegressionScratch


def mean_squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot


def run_training(learning_rate=0.05, n_iterations=1000):
    X, y, true_weights, true_bias = generate_linear_data(n_samples=500, noise_std=1.0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_ratio=0.2)

    model = LinearRegressionScratch(learning_rate=learning_rate, n_iterations=n_iterations)
    model.fit(X_train, y_train)

    y_pred_test = model.predict(X_test)

    results = {
        "model": model,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred_test": y_pred_test,
        "test_mse": mean_squared_error(y_test, y_pred_test),
        "test_r2": r2_score(y_test, y_pred_test),
        "learned_weights": model.weights,
        "learned_bias": model.bias,
        "true_weights": true_weights,
        "true_bias": true_bias,
    }
    return results


if __name__ == "__main__":
    results = run_training()

    print("Learned weights:", results["learned_weights"])
    print("True weights:   ", results["true_weights"])
    print("Learned bias:", results["learned_bias"])
    print("True bias:   ", results["true_bias"])
    print("Test MSE:", results["test_mse"])
    print("Test R^2:", results["test_r2"])
    print("Final training loss:", results["model"].loss_history[-1])
