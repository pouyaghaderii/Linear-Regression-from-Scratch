# Theoretical Background: Understanding Numerical Gradient Checking

This document explains the mathematical reasoning behind `src/gradient_check.py`. It covers why the central difference formula provides a valid approximation of a derivative and why it is more accurate than the simpler one-sided difference method.

## The Central Difference Formula

The central difference method approximates a derivative by evaluating the function at two points, one slightly above and one slightly below the parameter value:

$$
\frac{\partial J}{\partial \theta} \approx \frac{J(\theta + \epsilon) - J(\theta - \epsilon)}{2\epsilon}
$$

## Why Does It Work? Understanding the Taylor Series Expansion

To understand why this formula works, we can expand the function `J` around `θ` using a Taylor series. We do this twice: once in the positive direction (`+ε`) and once in the negative direction (`-ε`).

For the positive direction:

$$
J(\theta + \epsilon) = J(\theta) + \epsilon J'(\theta) + \frac{\epsilon^2}{2}J''(\theta) + \frac{\epsilon^3}{6}J'''(\theta) + \dots
$$

For the negative direction:

$$
J(\theta - \epsilon) = J(\theta) - \epsilon J'(\theta) + \frac{\epsilon^2}{2}J''(\theta) - \frac{\epsilon^3}{6}J'''(\theta) + \dots
$$

Now, subtract the second expansion from the first. Notice that all even-order terms cancel out, including `J(θ)` and the `ε²` term:

$$
J(\theta+\epsilon) - J(\theta-\epsilon) = 2\epsilon J'(\theta) + \frac{2\epsilon^3}{6}J'''(\theta) + \dots
$$

Next, divide both sides by `2ε`:

$$
\frac{J(\theta+\epsilon) - J(\theta-\epsilon)}{2\epsilon} = J'(\theta) + \frac{\epsilon^2}{6}J'''(\theta) + \dots
$$

As we can see, the result consists of the actual derivative `J'(θ)` plus an error term whose leading coefficient is proportional to `ε²`.

This means that the approximation error is of order `O(ε²)`.

## Why Is This Better Than a One-Sided Difference?

The simpler one-sided difference formula is:

$$
\frac{J(\theta+\epsilon) - J(\theta)}{\epsilon}
$$

Unlike the central difference method, this formula only uses the first Taylor series expansion. As a result, the even-order terms do not cancel out.

Its approximation error is therefore `O(ε)` rather than `O(ε²)`.

This makes the one-sided method noticeably less accurate for the same step size `ε`, which is why the central difference formula is used in this implementation.

## Why Do We Run the Check at a Random Point Instead of Using Zero Initialization?

Some bugs may only become visible when the parameters have non-zero values.

For example, a sign error might not cause any noticeable problem when all weights are initialized to zero, but it could produce incorrect results once the weights have non-zero values.

If we only tested the gradients at the all-zero initialization, we might never detect this type of bug.

Using a random, non-trivial parameter point makes the test more thorough and provides a better way to check whether the implementation is correct.

## Why Use Relative Error Instead of Absolute Error?

The relative error is calculated using the following formula:

$$
\text{relative error} = \frac{\|\text{analytical} - \text{numerical}\|}{\|\text{analytical}\| + \|\text{numerical}\|}
$$

Using an absolute error threshold, such as requiring the difference to be smaller than `0.001`, can be misleading.

The reason is that gradient values can vary significantly in magnitude depending on the situation. Sometimes they are very large, while in other cases they are extremely small.

Relative error takes the magnitude of the gradients into account. This makes it possible to use the same threshold, typically `< 1e-7`, across different scales of gradient values.
