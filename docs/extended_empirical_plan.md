# Plan: extended empirical saddlepoint (EES)

Status: done, `ExtendedEmpiricalSaddlePointApprox`, `tests/test_extended_empirical.py`,
`examples/example_extended_empirical.py`.

Goal: estimate a density from a sample, in any dimension and at any point, inside or outside the
data. The plain empirical saddle point exists only inside the convex hull of the sample.

## Sources

- Fasiolo, Wood, Hartig and Bravington (2018), Electron. J. Stat. 12(1), 1544-1578. Skill
  `fasiolo-wood-ees` in the literature repo. Equation numbers below are the paper's.
- The authors' R package `esaddle`, read for its conventions. No code was copied.

## The method

```
K(t; x) = g(x) K_n(t) + (1 - g(x)) (t'mu + t'Sigma t / 2)                  (8)
g(x)    = [ (1 + u + u^2/2) / exp(u) ]^gamma,  u = squared Mahalanobis     (11)
```

The saddle point equation in `t` is solved with `x` in the weight fixed. `gamma` is chosen by
k-fold cross-validation of the normalized density (Algorithm 2).

## Decisions

- **No change to the CGF classes.** For a fixed point the blend is an ordinary cgf, but every
  point has its own, so a stand-alone class holds the sample.
- **`gamma` as in the paper.** `esaddle` divides its `decay` by `d^2` and downweights outliers;
  neither is done here. The covariance matrix is divided by `n`, like the empirical cgf.
- **The cdf is Lugannani-Rice** with the blended cgf. The paper has no cdf. The formula assumes a
  single cgf, so the result is not the integral of the pdf, and it can dip slightly. Integrating
  the pdf is consistent, but was no more accurate, and on a fixed grid it missed the cliff at the
  edge of the data (a tail off by 270%).
- **Normalization** by adaptive quadrature in one dimension, by importance sampling above that.

## Findings

Kullback-Leibler divergence from the truth, `n = 1000`, from the example:

| sample               | EES   | kernel | normal |
| -------------------- | ----- | ------ | ------ |
| exponential          | 0.013 | 0.123  | 0.430  |
| two humps            | 0.083 | 0.020  | 0.174  |
| two skewed variables | 0.054 | 0.221  | 0.610  |

- **It is a density estimator, not a tool for tail risk.** Inside the data, counting the sample
  gives tail probabilities that are usually as good. Beyond it the tail is normal: for a Student
  t(3), 1000 observations, the 0.1% tail probability came out as 8e-10.
- The cdf dips by up to 0.006, near the edge of the sample, for `gamma` around 1e-3 or less. No
  dips were seen at 0.01 and above.
- The importance sampling proposal of the paper, a normal, has twice the standard error on
  skewed data of the mixture with a kernel estimate used here.

## Left out

Synthetic likelihood fitting, sampling, gradients, marginals, conditionals and a cdf in more than
one dimension, and the density of a sample mean.
