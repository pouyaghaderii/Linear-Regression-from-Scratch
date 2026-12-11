# Mathematical Derivation: Linear Regression Gradients

This document explains, step by step, how the gradient formulas used in `src/linear_regression.py` are derived. Rather than simply presenting the final formulas, the focus is on understanding the mathematical reasoning behind each step and showing how we arrive at the results.

## Setup

Suppose we have `m` training examples, each containing `n` features. We define the following:

- `X ∈ R^(m×n)` — the feature matrix containing all training examples.
- `y ∈ R^m` — the actual target values.
- `w ∈ R^n` — the weight vector that the model needs to learn.
- `b ∈ R` — the bias term that the model also needs to learn.

For each training example `i`, the model makes a prediction using the following equation:

$$
\hat{y}_i = \sum_{k=1}^{n} w_k x_{i,k} + b
$$

## Cost Function

To measure how far the model's predictions are from the actual target values, we use the Mean Squared Error (MSE) cost function. We include a factor of `1/2` in the formula to make the differentiation process simpler, as explained in the following steps:

$$
J(w, b) = \frac{1}{2m} \sum_{i=1}^{m} (\hat{y}_i - y_i)^2
$$

## Step 1 — Taking the Derivative with Respect to a Single Weight `w_j`

Our cost function is calculated using all `m` training examples. Therefore, when taking the derivative with respect to a weight `w_j`, we must consider the contribution of every training example.

We can first calculate the derivative of the cost contributed by a single example using the chain rule:

$$
\frac{\partial}{\partial w_j}
\left[
\frac{1}{2m}(\hat{y}_i-y_i)^2
\right]
=
\frac{\partial}{\partial \hat{y}_i}
\left[
\frac{1}{2m}(\hat{y}_i-y_i)^2
\right]
\cdot
\frac{\partial \hat{y}_i}{\partial w_j}
$$

Since the total cost is the sum of the contributions from all training examples, we must sum these derivatives over all `m` examples:

$$
\frac{\partial J}{\partial w_j}
=
\sum_{i=1}^{m}
\frac{\partial}{\partial w_j}
\left[
\frac{1}{2m}(\hat{y}_i-y_i)^2
\right]
$$

We will calculate each part separately in the next step.

## Step 2 — Calculating Each Part Separately

To make the derivation easier to follow, we calculate the two derivatives separately.

**First part — Derivative of `J` with respect to `ŷ_i`:**

$$
\frac{\partial J}{\partial \hat{y}_i} = \frac{1}{2m} \cdot 2(\hat{y}_i - y_i) = \frac{1}{m}(\hat{y}_i - y_i)
$$

When we differentiate the squared term, the exponent `2` comes down as a coefficient. This cancels out the `1/2` factor that we included in the cost function. This is exactly why we added that factor in the first place.

**Second part — Derivative of `ŷ_i` with respect to `w_j`:**

Recall that the prediction equation can be written as:

$$
\hat{y}_i = w_1 x_{i,1} + w_2 x_{i,2} + ... + w_j x_{i,j} + ... + b
$$

When taking the derivative with respect to `w_j`, all terms that do not contain this weight become zero. As a result, only the term containing `w_j` remains:

$$
\frac{\partial \hat{y}_i}{\partial w_j} = x_{i,j}
$$

## Step 3 — Combining the Results Using the Chain Rule

Now that we have calculated both parts, we can combine them using the chain rule.

Since the cost function considers all `m` training examples, we sum the contribution of each example to obtain the complete derivative:

$$
\frac{\partial J}{\partial w_j} = \sum_{i=1}^{m} \frac{1}{m}(\hat{y}_i - y_i) \, x_{i,j} = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}_i - y_i) \, x_{i,j}
$$

This gives us the derivative of the cost function with respect to a single weight `w_j`.

## Step 4 — Extending the Derivative to All Weights Using Matrix Operations

Instead of calculating the derivative separately for every weight, we can combine all the individual derivatives into a single matrix expression.

By stacking the result for every weight `j`, we obtain the following equivalent expression:

$$
\frac{\partial J}{\partial w} = \frac{1}{m} X^T (\hat{y} - y)
$$

This matrix multiplication produces exactly the same result as the summation in the previous step. The reason is that row `j` of `X^T` corresponds to column `j` of `X`, which contains all the values `x_{i,j}`. Multiplying it by the error vector `(ŷ - y)` calculates the required sum for each weight simultaneously.

## Step 5 — Taking the Derivative with Respect to the Bias

We now calculate the derivative of the cost function with respect to the bias term `b`.

Looking at the prediction equation, we can see that the bias is added directly to the weighted sum and has no additional coefficient. Therefore:

$$
\frac{\partial \hat{y}_i}{\partial b} = 1
$$

Using this result and applying the same differentiation process, we get:

$$
\frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}_i - y_i)
$$

## Result

The two gradient formulas derived above are exactly the ones implemented in the `compute_gradients()` function in `src/linear_regression.py`.

This means that each part of the implementation has a direct mathematical explanation in the derivation above, rather than simply relying on formulas that were memorized or copied.

## Validation

Deriving the gradient formulas by hand is an important step, but it does not automatically guarantee that the implementation is correct.

For this reason, the next step in the project is **numerical gradient checking**, which is implemented in `src/gradient_check.py`.

This process compares the analytical gradients derived above with numerical approximations of the same gradients. By comparing the two results, we can identify potential mistakes in either the mathematical derivation or its implementation in code.
