# Linear Regression from Scratch

## Why this project?

Most people learn linear regression by calling `sklearn.LinearRegression().fit()`
and never actually see what happens underneath. I wanted to build it myself:
derive the math by hand, implement it with only NumPy, and *prove* (not just
assume) that it works by checking my gradients numerically and comparing my
results against scikit-learn.

This is the first project in a series where I'm building up a machine
learning portfolio from the ground up, starting with fundamentals before
moving on to applied and research-level work.

## What's implemented

- Multivariate linear regression trained with batch gradient descent, using
  only NumPy for the core algorithm
- A hand-derived gradient, documented step by step in
  [`docs/derivation.md`](docs/derivation.md)
- Numerical gradient checking, with the theory behind it in
  [`docs/gradient_checking_theory.md`](docs/gradient_checking_theory.md)
- A comparison against scikit-learn's `LinearRegression`
- An exploratory notebook on how the learning rate affects convergence
- Unit tests that automate all of the above checks

## Problem setup

Given `m` training examples with `n` features, `X ∈ R^(m×n)`, and targets `y ∈ R^m`, learn weights `w ∈ R^n` and a bias `b` such that `ŷ = Xw + b` minimizes the cost function defined as half of the Mean Squared Error (MSE):

$$
MSE = \frac{1}{m}\sum_{i=1}^{m}(\hat{y}_i-y_i)^2
$$

To simplify the gradient calculations, we include a factor of `1/2` in the cost function:

$$
J(w,b) = \frac{1}{2m}\sum_{i=1}^{m}(\hat{y}_i-y_i)^2
= \frac{1}{2}MSE
$$

$$J(w, b) = \frac{1}{2m} \sum_{i=1}^{m} (\hat{y}_i - y_i)^2$$

The gradients derived in `docs/derivation.md` are:

$$\frac{\partial J}{\partial w} = \frac{1}{m} X^T (\hat{y} - y), \qquad \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}_i - y_i)$$

## Data

I used synthetic data with a known ground truth,
`y = 3·x1 − 2·x2 + 0.5·x3 + 5 + noise` (500 samples, Gaussian noise with
std 1.0, 80/20 train/test split). Knowing the true parameters in advance
means I can check whether the model actually *recovers* them, instead of
only checking that it fits something.

## Results

**Recovered parameters** (learning rate 0.05, 1000 iterations):

| Parameter | True value | Learned value |
|-----------|-----------:|--------------:|
| w1        |       3.00 |          3.01 |
| w2        |      −2.00 |         −1.99 |
| w3        |       0.50 |          0.49 |
| bias      |       5.00 |          4.83 |

**Test set performance:** MSE = 1.194, R² = 0.989.

**Validation checks:**

| Check | Result |
|-------|--------|
| Gradient check, relative error (weights) | 1.5e-11 |
| Gradient check, relative error (bias) | 2.8e-11 |
| Difference in weights vs. scikit-learn (L2 norm) | 1.4e-15 |
| Unit tests | 7 / 7 passing |

The recovered values are close to the truth but not identical, which is
expected: with noisy data, even the exact least-squares solution doesn't
land exactly on the true parameters. Notably, scikit-learn's solution
matches mine to about 15 decimal places, so the remaining gap comes from
the noise in the data, not from my implementation.

![Loss curve](results/loss_curve.png)

![Predicted vs actual](results/predictions_vs_actual.png)

### Learning rate exploration

[`notebooks/learning_rate_exploration.ipynb`](notebooks/learning_rate_exploration.ipynb)
compares several learning rates. Rates from 0.001 to 0.1 all move steadily
toward the minimum, but at very different speeds (0.1 settles in under 25
iterations, while 0.001 is still far from done after 200). A rate of 0.3
diverges completely.

![Learning rate comparison](results/learning_rate_comparison.png)

## How to run

```bash
pip install -r requirements.txt

cd src
python train.py            # train and print metrics
python gradient_check.py   # verify gradients numerically
python compare_sklearn.py  # compare against scikit-learn
python visualize.py        # regenerate the plots in results/

cd ..
pytest                     # run the unit tests
```

## Project structure

```
linear-regression-from-scratch/
├── src/
│   ├── data.py                # synthetic data + train/test split
│   ├── linear_regression.py   # the model
│   ├── gradient_check.py      # numerical gradient validation
│   ├── train.py               # training and evaluation
│   ├── compare_sklearn.py     # comparison with scikit-learn
│   └── visualize.py           # plots
├── docs/                      # mathematical derivations
├── notebooks/                 # learning rate exploration
├── tests/                     # unit tests
├── results/                   # generated figures
├── requirements.txt
└── LICENSE
```

## What I learned

- Writing the gradient derivation out by hand made the code feel less
  arbitrary. Every line of `compute_gradients` maps to a specific step
  in the derivation.
- Gradient checking is cheap and catches the kind of mistake that
  otherwise stays invisible, since a wrong gradient can still produce
  a loss that goes down.
- Using synthetic data with known parameters turned "does it work?"
  into a question with an actual answer.
- Learning rate isn't just "smaller is safer". Too small is slow, and
  too large doesn't merely slow things down, it breaks convergence entirely.

## Limitations and possible extensions

- Only batch gradient descent is implemented. Stochastic and mini-batch
  variants are natural next steps.
- Features aren't standardized. Here they share a similar range, but on
  real data, feature scaling would matter a lot for convergence.
- The closed-form solution (normal equations) isn't implemented here,
  though it would make a good comparison against gradient descent.
- No regularization (Ridge / Lasso) yet.
- Everything is tested on synthetic data. Real datasets bring problems
  like correlated features and outliers that this project doesn't touch.
