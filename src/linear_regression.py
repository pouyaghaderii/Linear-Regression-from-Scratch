
import numpy as np


class LinearRegressionScratch:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.loss_history = []

    def _predict(self, X, weights, bias):
        return X @ weights + bias

    def compute_cost(self, X, y, weights, bias):
        m = X.shape[0]
        y_hat = self._predict(X, weights, bias)
        return (1 / (2 * m)) * np.sum((y_hat - y) ** 2)

    def compute_gradients(self, X, y, weights, bias):
        m = X.shape[0]
        y_hat = self._predict(X, weights, bias)
        error = y_hat - y  # how far off each prediction is

        dw = (1 / m) * (X.T @ error)
        db = (1 / m) * np.sum(error)
        return dw, db

    def fit(self, X, y):
        
        n_features = X.shape[1]
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iterations):
            dw, db = self.compute_gradients(X, y, self.weights, self.bias)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            cost = self.compute_cost(X, y, self.weights, self.bias)
            self.loss_history.append(cost)

        return self

    def predict(self, X):
        if self.weights is None:
            raise RuntimeError("Model has not been fit yet. Call fit() first.")
        return self._predict(X, self.weights, self.bias)
