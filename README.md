# spapprox

Saddle point approximations of probability distributions from their cumulant generating
functions, in Python.

If you know the cumulant generating function (cgf) of a random variable or random vector,
`spapprox` approximates its pdf, cdf and quantiles. This is especially useful for sums and
means of independent random variables, and for resampling distributions such as the
bootstrap, where the cgf is easy to write down but the distribution is not.

The implementation follows Ronald W. Butler (2007), *Saddlepoint Approximations with
Applications*. As he puts it:

> Among the various tools that have been developed for use in statistics and probability
> over the years, perhaps the least understood and most remarkable tool is the saddlepoint
> approximation. It is remarkable because it usually provides probability approximations
> whose accuracy is much greater than the current supporting theory would suggest.

## Installation

```bash
pip install spapprox
```

`spapprox` requires Python 3.11 or later. Optional dependencies, installed as extras:

- `numdiff`: [numdifftools](https://pypi.org/project/numdifftools/), the default numerical
  differentiation backend, used when a cgf has no analytic derivatives.
- `findiff`: [findiff](https://pypi.org/project/findiff/) (>= 0.11), an alternative finite
  difference backend.
- `fastnorm`: [fastnorm](https://pypi.org/project/fastnorm/), for faster bivariate normal
  cdf evaluation.
- `all`: all of the above.

```bash
pip install "spapprox[all]"
```

## Why cumulant generating functions?

The cgf of a random variable `X` is `K(t) = log E[exp(t X)]`. It determines the
distribution, its derivatives at zero are the cumulants (`K'(0)` is the mean and `K''(0)`
the variance), and it is **additive over independent random variables**: the cgf of
`X + Y` is `K_X(t) + K_Y(t)`. You cannot simply add distribution functions, but you can
add cgfs.

The saddle point approximation then recovers the density from the cgf:

```
f(x) ≈ exp(K(t) - t x) / sqrt(2 π K''(t)),   where t solves K'(t) = x.
```

`K'(t) = x` is the *saddle point equation*. The cdf follows from the
Lugannani-Rice or Barndorff-Nielsen formulas. The
[Wikipedia page](https://en.wikipedia.org/wiki/Saddlepoint_approximation_method) is a good
introduction.

## Quick start

Build a cgf, combine cgfs if needed, and pass the result to an approximation class:

```python
import numpy as np
import scipy.stats as sps
import spapprox as spa

# The sum of a standard normal and an independent exponential with scale 2
cgf = spa.norm(loc=0, scale=1) + spa.exponential(scale=2)
approx = spa.UnivariateSaddlePointApprox(cgf)

approx.pdf(x=[0.0, 2.0, 5.0])
approx.cdf(x=[0.0, 2.0, 5.0])  # Lugannani-Rice by default, unless very skewed
approx.ppf([0.05, 0.5, 0.95])

# Check against the exact distribution in a simple case
cgf_normal = spa.norm(loc=0, scale=1)
spa_normal = spa.UnivariateSaddlePointApprox(cgf_normal)
t = np.linspace(-3, 3)
x = cgf_normal.dK(t)
np.allclose(spa_normal.pdf(t=t), sps.norm.pdf(x))
```

Every `pdf` and `cdf` takes either the point `x` or the saddle point `t`. Passing `x` solves
the saddle point equation for every value. Passing `t` (and getting `x = cgf.dK(t)`) avoids
that, which is much faster for plotting a whole curve. To evaluate at many `x` values
repeatedly, call `approx.fit_saddle_point_eqn()` first to tabulate the solution.

## Features

- **Algebra on cgfs:** `cgf1 + cgf2` is the sum of independent random variables, `a * cgf + b`
  an affine transformation, `mcgf[i]` a marginal, and `mcgf.ldot(A)` the linear transformation
  `A X` of a random vector. `cgf.tilt(s)` reweights the distribution by `exp(s x)`, which turns
  `E[exp(s X) 1{X <= x}]` into a cdf and so an option price into two (Rogers and Zane, 1999).
- **Univariate approximations** (`UnivariateSaddlePointApprox`): pdf, cdf (Lugannani-Rice or
  Barndorff-Nielsen, or with a nonnormal base, `backend="auto"`, the default for a skewed variable) and ppf. `logpdf` stays finite far in the tails and gives a likelihood
  for fitting the parameters of a cgf. `UnivariateSaddlePointApproxMean` approximates the
  distribution of a sample mean.
- **Risk measures:** `partial_expectation` approximates `E[X 1{X <= x}]` (or the upper tail)
  following Martin (2006) or Butler and Wood (2004), and `expected_shortfall(q)` the
  expected shortfall `E[X | X > VaR_q]`, with the value-at-risk `VaR_q` from `ppf`, by default
  with the more accurate Butler and Wood version. For a skewed variable both integrate the cdf by default. `expected_excess(x)` is `E[(X - x)^+]`, the payoff
  of a call option or a stop-loss contract, following Huang and Oosterlee (2011), also for lattice
  variables.
- **Discrete (lattice) variables:** pass the span of the lattice, e.g. `cdf(x, delta=1)` or
  `pdf(x, delta=1)`, for the continuity-corrected cdf or the probability mass function. The
  mean of `n` counts has span `1/n`, so pass `delta=1/n` to `UnivariateSaddlePointApproxMean`.
- **Multivariate approximations** (`MultivariateSaddlePointApprox`,
  `BivariateSaddlePointApprox`): joint pdf, marginals, and the joint cdf following Kolassa
  (2003) or Kolassa and Li (2010), in any dimension. The bivariate class adds Wang (1990a).
- **Conditional distributions:** `P(X_i ≤ x | X_J = x_J)` with the double saddle point
  approximation of Skovgaard (1987), or Kolassa (1996) with `backend="Kolassa"`. Two
  variables of interest are supported too (Kolassa and Li, 2010).
- **Transform-domain bootstrap:** the bootstrap distribution of a sample mean without
  resampling, by combining `univariate_empirical` and `univariate_sample_mean`; for a vector
  mean, also conditionally on some of its components (Booth, Hall and Wood, 1992), with
  `multivariate_empirical` and `multivariate_sample_mean`.
- **Any smooth statistic** (Easton and Ronchetti, 1986; Wang, 1992): `truncated_cgf` builds an
  approximate cgf from the first four cumulants of a statistic, and `von_mises_cumulants`
  estimates those from a sample without resampling, which gives an approximate bootstrap
  distribution of, e.g., a correlation coefficient or a variance ratio.
- **Monte Carlo conditional bootstrap** (`ConditionalBootstrap`, in `spapprox/bootstrap.py`):
  the kernel-smoothed conditional bootstrap of Booth, Hall and Wood (1992) for smooth functions
  of means, nonpivotal or pivotal (Studentized, error O(n^{-1}) instead of O(n^{-1/2})), with
  importance resampling by exponential tilting (`optimal_tilt`), a plug-in bandwidth
  (`conditional_bootstrap_bandwidth`) and conditional confidence intervals. No cgf needed.
- **Estimating equations and resampling** (`EstimatingEquationSaddlePointApprox`,
  `MultivariateEstimatingEquationSaddlePointApprox`): the distribution of the root of a
  randomly weighted estimating equation (Daniels, 1983; Booth and Butler, 1990). This covers
  the multinomial and Dirichlet bootstrap, the delete-m jackknife and permutation tests, and
  the studentized bootstrap with bootstrap-t intervals for the mean and Huber's M-estimates
  (`StudentizedMeanSaddlePointApprox`, `StudentizedHuberSaddlePointApprox`).
- **Ratios** (`RatioSaddlePointApprox`): the density, cdf and quantiles of a ratio `X / Y`
  from the joint cgf of `(X, Y)`, also when the denominator takes both signs (Broda and Kan,
  2016), e.g., a bootstrapped ratio of means or a generalized confidence interval for a ratio
  of regression coefficients. Exact for normal `(X, Y)`. Ratios of quadratic forms in normal
  variables with `RatioSaddlePointApprox.from_quadratic_forms`, e.g., the Durbin-Watson
  statistic or an instrumental variables estimator.
- **Mixtures and compound sums:** `mixture` gives the cgf of a finite mixture,
  `log sum p_i exp(K_i(t))`, and `compound` / `compound_poisson` the cgf of a random sum
  `Y_1 + ... + Y_N`, `K_N(K_Y(t))`, e.g., aggregate losses in insurance and operational risk.
  Both feed into further algebra, such as the mean of i.i.d. regime draws, and both take random
  vectors: a regime model for several returns, claims that hit several lines of business at
  once, or dependent claim counts per line (the common shock model), with the joint cdf and the
  VaR and expected shortfall contributions per line.
  `MixtureSaddlePointApprox` mixes the approximations of components and point masses: exact
  for normal components, it keeps every mode of a multimodal mixture, and
  `MixtureSaddlePointApprox.from_compound` splits off the atom `P(S = 0) = P(N = 0)` of a
  compound sum, with VaR and expected shortfall.
  `MultivariateMixtureSaddlePointApprox` does the same for random vectors: its `from_compound`
  splits off the years in which some lines of business have no claims and lose exactly zero,
  with the joint cdf, the marginals and the total loss, and the distribution of one line given the
  loss of another, down to the probability that it had no claims.
  `MixtureSaddlePointApprox.from_bootstrap_outlier` approximates the bootstrap distribution
  of the mean of a sample with one or more outliers (Kuonen, 2001, section 5.2): one component
  per number of times each outlier is resampled, so the bumps of the distribution survive.
- **Credit risk:** `creditrisk_plus` gives the cgf of the portfolio loss in the CreditRisk+
  model, a sum of compound Poisson and compound negative binomial sums with `discrete`
  severities, optionally with sectors correlated through a common gamma factor
  (`background_var`). `expected_shortfall(backend="Gordy")` turns the expected shortfall of a
  nonnegative loss into a tail probability of the size-biased loss (`size_biased`), which also
  gives the coherent expected shortfall of a lattice loss (`delta=1`).
  `MixtureSaddlePointApprox.from_gaussian_copula` and `from_vasicek` give the loss in the
  (multi-factor) Gaussian copula default model, as a mixture over the factors of
  `bernoulli_portfolio` losses; `split="auto"` also mixes over the defaults of a few loans far
  larger than the others. Risk contributions of the obligors: `var_contributions`
  (`E[X_i | L = VaR]`) and `es_contributions` (`E[X_i | L >= VaR]`, or the contributions to
  the coherent expected shortfall with `q=` and `delta=`), of first or second order, for
  CreditRisk+ (`creditrisk_plus_tilted_mean`), the Gaussian copula and any portfolio with a
  joint cgf.
- **Density estimation from a sample** (`ExtendedEmpiricalSaddlePointApprox`): the extended
  empirical saddle point density of Fasiolo et al. (2018), in any dimension, which blends the
  empirical cgf with a normal one so that it also exists outside the data. The tuning parameter
  is chosen by cross-validation. Best for skewed data and several dimensions; the tails are
  normal in the end, so do not extrapolate the risk of a heavy-tailed variable with it. In one
  dimension also the cdf and quantiles.
- **Marginals of transformed vectors** (`MarginalSaddlePointApprox`): the density and cdf of
  `Y_1` where `X = g(Y)` has a bivariate cgf (Daniels and Young, 1991), e.g., the noncentral
  and doubly noncentral t, which have no moment generating function themselves. By the Laplace
  approximation or, where that fails, by numerical integration (`backend="integrate"`).
- **Smooth functions of several means** (`SmoothFunctionSaddlePointApprox`): the cdf and quantiles
  of `g(X)` for a random vector `X` of any dimension (DiCiccio, Martin and Young, 1994), e.g., the
  bootstrap distribution of a correlation or a regression slope without resampling. It assumes
  one most likely point per value of `g`, and warns when it finds a second one that matters.
- **Quadratic forms in normal variables:** `quadratic_form` and `weighted_chi2`, with
  `imhof_sf`, Imhof's (1961) exact tail, as a reference.
- **Shape of a gamma distribution** (`GammaShapeInference`): tests, confidence intervals and a
  median unbiased estimate of the shape when the scale is unknown, from the distribution of the
  log ratio of the arithmetic to the geometric mean (`gamma_log_ratio`). They hold their level
  in small samples; with shape 1 as the null hypothesis it is a test for exponential data.
- **Sensitivity of a compound sum:** `compound_sensitivity(count, severity, s, x)` tells how much
  `P(S > s)` changes when a small fraction of the claims gets the size `x` (Gatto, 2018).
- **Ruin probabilities:** `RuinProbability(claims, intensity, premium)` gives the
  infinite-horizon ruin probability `psi(u)` in the Cramér-Lundberg model, from the compound
  geometric (Pollaczek-Khinchine) representation with `equilibrium(claims)`, the cgf of the
  integrated tail distribution. Also the adjustment coefficient, the Cramér-Lundberg
  approximation, and the sensitivity of `psi(u)` to extra claims of a given size (Gatto, 2020).
  With `diffusion=sigma` the capital also follows a Brownian motion. `psi(u, t)` gives ruin
  before time `t` (Gatto and Baumgartner, 2016): accurate for capital of several mean claims,
  poor for small capital and with diffusion.

### Available cgfs

| Univariate | Multivariate | Transformations |
|---|---|---|
| `norm`, `exponential`, `gamma`, `beta` (`beta(1, 1)` is the uniform), `inverse_gaussian`, `gumbel`, `loggamma`, `logbeta`, `gamma_log_ratio`, `truncated_gamma`, `chi` (Rayleigh, Maxwell), `chi2`, `noncentral_chi2`, `weighted_chi2`, `quadratic_form` (in normal variables), `laplace`, `asymmetric_laplace`, `generalized_normal`, `asymmetric_generalized_normal`, `half_normal`, `half_logistic`, `hyperbolic_secant`, `poisson`, `bernoulli`, `binomial`, `negative_binomial`, `geometric` | `multivariate_norm`, `multivariate_quadratic_form` (several quadratic forms in the same normal vector), `bivariate_gamma`, `jensen_multivariate_gamma`, `multinomial`, `bivariate_poisson` | `univariate_empirical`, `multivariate_empirical` (the empirical distribution of a sample), `finite_population_sum` (sum of a sample drawn without replacement), `univariate_sample_mean`, `multivariate_sample_mean`, `mixture` (finite mixture), `two_piece` (skewed version of any symmetric distribution), `folded` (absolute value of a symmetric variable), `compound`, `compound_poisson` (random sums), `equilibrium` (integrated tail distribution), `size_biased`, `truncated_cgf` (from the first four cumulants of a statistic), `discrete` (finite discrete distribution), `creditrisk_plus` (CreditRisk+ portfolio loss) |

Any other cgf can be supplied directly with `UnivariateCumulantGeneratingFunction` or
`MultivariateCumulantGeneratingFunction`. Derivatives you do not supply are computed
numerically. A `Domain` describes where the cgf is finite.

## Examples

### Conditional distributions

```python
cgf = spa.multivariate_norm(loc=[0, 0], cov=[[1, 0.5], [0.5, 1]])
spa_mvn = spa.MultivariateSaddlePointApprox(cgf)
# X_0 given X_1 = 0.3: the dict says which variable is given, the others are of interest
spa_mvn.conditional_cdf([-1, 0, 1], given={1: 0.3})
spa_mvn.conditional_pdf([-1, 0, 1], given={1: 0.3})  # normalized, normalize_pdf=False to skip
spa_mvn.conditional_ppf([0.05, 0.95], given={1: 0.3})
spa_mvn.ppf(0.5)  # equicoordinate quantile: the point (c, c) with P(X_0 <= c, X_1 <= c) = 0.5
```

### Estimating equations and resampling

The root `τ̂` of the randomly weighted estimating equation `Σ_i ψ(x_i; τ) W_i = 0`,
optionally conditional on `Σ_i W_i`, depends on the resampling scheme through the weights:

- Poisson weights given their sum `n` give the multinomial bootstrap.
- Exponential weights give the Dirichlet bootstrap.
- Bernoulli weights given `n - m` give the delete-m jackknife.

```python
x = np.array([9.6, 10.4, 13.0, 15.0, 16.6, 17.2, 17.3, 21.8, 24.0, 33.8])
ee = spa.EstimatingEquationSaddlePointApprox.from_resampling(
    lambda x, tau: x - tau, x, spa.exponential(), given=len(x), bracket=(x.min(), x.max())
)
ee.cdf([15, 18, 21])
ee.ppf([0.05, 0.95])
```

`cdf` and `ppf` solve saddle point equations for every value. After `ee.fit_cdf()`, pass
`interpolate=True` to interpolate the tabulated cdf instead. This is much faster, and
accurate up to the resolution of the table. For a discrete `S(τ)`, e.g. a mean of integer
data under the multinomial bootstrap, pass `delta=1` to `from_resampling` for the
continuity-corrected cdf.

For a vector `τ`, e.g. the coefficients of a regression,
`MultivariateEstimatingEquationSaddlePointApprox(psi, x, weights, given)` approximates the
joint density. Its marginals come from a tabulated grid (`fit_pdf`, `marginal_cdf`,
`marginal_ppf`), or, much faster, by integrating out the other components with Laplace's
method (`backend="laplace"`), Temme's tail approximation (`backend="temme"`) or adaptive
numerical integration (`backend="integrate"`). `marginal_cdf(..., tail="upper")` gives small
upper-tail p-values directly, without the rounding error of one minus the cdf; so do the `cdf`
of the studentized classes below and of `MarginalSaddlePointApprox`.

`StudentizedMeanSaddlePointApprox(x)` builds on this for the bootstrap distribution of the
studentized mean (Daniels and Young, 1991), and gives the bootstrap-t confidence interval for
the mean without resampling:

```python
sb = spa.StudentizedMeanSaddlePointApprox(x)
sb.cdf(z)              # P(Z* <= z), Z* = (mean* - mean) / sd*
sb.interval(0.95)      # bootstrap-t interval for the mean
```

`StudentizedHuberSaddlePointApprox(x, scale="proposal2")` does the same for Huber's M-estimate
of location, with Huber's proposal 2, the MAD or a fixed scale (Kuonen, 2001, Section 6.4).

If the sample holds an outlier, the studentized mean has a different distribution for each
number of times it is resampled. Name it, `StudentizedMeanSaddlePointApprox(x, outlier=19)`, and
the approximation is split by that number. Huber's M-estimate has the same option, but needs it
only for proposal 2 with a small sample or a large `k`.

### Example scripts

The [`examples`](https://github.com/mvds314/spapprox/tree/main/examples) folder contains
standalone scripts. They need `matplotlib`, and `example_nonparametric_bootstrap.py` also
needs `statsmodels`.

| Script | Shows |
|---|---|
| [`basic_example.py`](https://github.com/mvds314/spapprox/blob/main/examples/basic_example.py) | pdf and cdf of the normal and exponential distributions |
| [`example_sum_random_variables.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_sum_random_variables.py) | sum of independent random variables |
| [`example_likelihood.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_likelihood.py) | maximum likelihood with the saddle point density: fit a compound Poisson-gamma model to yearly totals, against the exact likelihood, and compute its tail |
| [`example_correlation_coefficient.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_correlation_coefficient.py) | distribution of a correlation coefficient from its first four cumulants (`truncated_cgf`), against exact values |
| [`example_von_mises_cumulants.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_von_mises_cumulants.py) | bootstrap distribution of a correlation coefficient without resampling (`von_mises_cumulants`), against a simulated bootstrap |
| [`example_bootstrap_correlation.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_bootstrap_correlation.py) | bootstrap distribution of a correlation as a smooth function of five means, against all 77,558,760 resamples (DiCiccio, Martin and Young, 1994, Table 1) |
| [`example_coupon_collector.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_coupon_collector.py) | coupon collector's problem: the number of draws needed to collect all coupons, a sum of geometric variables, against exact values |
| [`example_parametric_bootstrap.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_parametric_bootstrap.py) | distribution of a sample mean |
| [`example_nonparametric_bootstrap.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_nonparametric_bootstrap.py) | bootstrap of the mean without resampling |
| [`example_bootstrap_multinomial.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_bootstrap_multinomial.py), [`example_bootstrap_dirichlet.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_bootstrap_dirichlet.py) | multinomial and Dirichlet bootstrap (Booth and Butler, 1990) |
| [`example_bootstrap_lattice.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_bootstrap_lattice.py) | continuity-corrected resampling of integer data |
| [`example_bootstrap_robust_estimator.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_bootstrap_robust_estimator.py) | bootstrap of Huber's M-estimator |
| [`example_bootstrap_outlier.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_bootstrap_outlier.py) | bootstrap of the mean with one and two outliers, split by the number of times they are resampled, against the exact distribution (Kuonen, 2001) |
| [`example_bootstrap_regression.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_bootstrap_regression.py) | bootstrap of regression coefficients (vector estimating equation) |
| [`example_studentized_bootstrap.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_studentized_bootstrap.py) | bootstrap distribution of the studentized mean and the bootstrap-t interval (Daniels and Young, 1991) |
| [`example_studentized_huber.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_studentized_huber.py) | studentized Huber M-estimate (proposal 2) and its bootstrap-t interval, copper data |
| [`example_outlier_studentized.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_outlier_studentized.py) | studentized mean and Huber M-estimate of a sample with an outlier, split by the number of times it is resampled, EMT6 data |
| [`example_studentized_bootstrap_coverage.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_studentized_bootstrap_coverage.py) | coverage of saddle point and Monte Carlo bootstrap-t intervals for the mean and Huber's proposal 2 (Kuonen, 2001, Table 7.4) |
| [`example_bootstrap_conditional.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_bootstrap_conditional.py) | saddle point conditional bootstrap of a vector mean (Booth, Hall and Wood, 1992, Table 3) |
| [`example_bootstrap_conditional_coverage.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_bootstrap_conditional_coverage.py) | coverage of Monte Carlo (pivotal, nonpivotal), saddle point and normal conditional intervals (Booth, Hall and Wood, 1992, Table 2) |
| [`example_jackknife_estimating_equation.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_jackknife_estimating_equation.py) | delete-m jackknife |
| [`example_permutation_one_sample.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_permutation_one_sample.py), [`example_permutation_two_sample.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_permutation_two_sample.py) | permutation tests |
| [`example_finite_population.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_finite_population.py) | mean of a sample drawn without replacement, against exact values (Wang, 1993, Table 2) |
| [`example_quadratic_form.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_quadratic_form.py) | quadratic forms in normal variables (Kuonen, 1999) and the Durbin-Watson statistic |
| [`example_ratio_quadratic_forms.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_ratio_quadratic_forms.py) | ratios of quadratic forms: the Durbin-Watson density and an instrumental variables estimator with a weak instrument |
| [`example_ratio.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_ratio.py) | ratios with a denominator of either sign: a bootstrapped ratio of means and generalized confidence intervals (Broda and Kan, 2016) |
| [`example_delta_gamma_var.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_delta_gamma_var.py) | delta-gamma Value-at-Risk and expected shortfall of an option portfolio (a quadratic form with a linear term) |
| [`example_expected_shortfall.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_expected_shortfall.py) | partial expectation and expected shortfall of a quadratic portfolio with one risk factor, against exact values (Broda and Paolella, 2012) |
| [`example_option_prices.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_option_prices.py) | option prices as two tail probabilities with `cgf.tilt(1)`, for a jump diffusion and a Brownian motion at a random time, against exact values (Rogers and Zane, 1999) |
| [`example_heston.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_heston.py) | option prices in the Heston model, from a cgf known only as the solution of ODEs, against exact values (Glasserman and Kim, 2009) |
| [`example_credit_portfolio_es.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_credit_portfolio_es.py) | VaR and expected shortfall of a credit portfolio in the Vasicek one-factor model, conditional on the factor, with Gordy's expected shortfall (Kwok and Zheng, 2018, Tables 5.1 and 5.2) |
| [`example_creditrisk_plus.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_creditrisk_plus.py) | loss distribution, VaR and expected shortfall of a CreditRisk+ portfolio, against an exact FFT, including the coherent lattice expected shortfall |
| [`example_compound_poisson.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_compound_poisson.py) | aggregate losses: compound Poisson-gamma cdf, VaR and expected shortfall, with the atom at zero split off |
| [`example_lines_of_business.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_lines_of_business.py) | two lines of business with common claims: joint cdf, VaR, expected shortfall and the contribution of each line, against exact values |
| [`example_lines_of_business_atoms.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_lines_of_business_atoms.py) | the same with few claims, where a line can lose exactly zero: joint cdf, quantiles and expected shortfall with these atoms split off |
| [`example_compound_sensitivity.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_compound_sensitivity.py) | how much the tail of a compound sum changes when a few claims of a given size are added (Gatto, 2018), against exact values |
| [`example_ruin_probability.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_ruin_probability.py) | ruin probability with hyperexponential claims: saddle point, Cramér-Lundberg and De Vylder against the exact value, and the sensitivity to the claim size |
| [`example_ruin_finite_horizon.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_ruin_finite_horizon.py) | ruin before a time horizon, with and without diffusion, against exact values and Monte Carlo |
| [`example_gamma_shape.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_gamma_shape.py) | tests and confidence intervals for the shape of a gamma distribution, and their coverage against the large-sample interval |
| [`example_mixture.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_mixture.py) | a two-regime mixture: one day by mixing component approximations, the mean of 20 days with the mixture cgf |
| [`example_test_no_effect.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_test_no_effect.py) | p-values of a test for no effect in nonparametric regression, the significance trace (Kuonen, 2001) |
| [`example_test_linearity.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_test_linearity.py) | p-values of a test for a straight line against a smooth curve, compared with exact values (Kuonen, 2001) |
| [`example_portmanteau.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_portmanteau.py) | Box-Pierce and Ljung-Box tests on the residuals of a fitted AR(1) model, with the limit distribution as a weighted chi-squared sum, and a weighted version |
| [`example_numdiff_backends.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_numdiff_backends.py) | numerical derivatives of a cgf with `numdifftools` and `findiff` |
| [`example_Wang1990.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_Wang1990.py), [`example_Kolassa2003.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_Kolassa2003.py) | bivariate and multivariate cdf, reproducing published tables |
| [`example_Kuonen2001.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_Kuonen2001.py) | tests of no effect and linearity on the Great Barrier Reef data, the coupon collector's problem, Huber's estimates and bootstrap-t coverage, reproducing published tables |
| [`example_BarndorffNielsenCox1979.py`](https://github.com/mvds314/spapprox/blob/main/examples/example_BarndorffNielsenCox1979.py) | double saddle point conditional pmf and cdf (with a cgf by quadrature) and conditional likelihood, reproducing published tables |

## Limitations and future work

- Multivariate support is not complete. For example, the Kolassa and Li cdf does not support
  mixed lattice and continuous components.
- The Kolassa and Li bivariate cdf (the default `backend="KL"`) does not factorize exactly
  for independent components (error up to about 5e-3 in tests). Its extension to more
  than two dimensions has not been checked against the literature yet.
- Without analytic derivatives, cgfs are differentiated numerically, which is slower and
  less accurate, in particular close to the boundary of the domain. The multivariate third
  derivative with `numdifftools` differentiates numerically twice and is slow.
- Most pdfs are normalized by numerical integration by default, which can be expensive. Pass
  `normalize_pdf=False`, or a known `pdf_normalization` to the constructor, to avoid it. The
  exceptions are ratios and `MarginalSaddlePointApprox`, which only normalize with
  `normalize_pdf=True`, and the univariate probabilities of a lattice (`pdf(x, delta=...)`).
- Ratios need the joint cgf of numerator and denominator, and the bivariate cdf backends
  `"KL"` and `"Wang"` also need it at the projections of the saddle point on the axes. For a
  cgf with a bounded domain, such as that of quadratic forms, these may lie outside the domain,
  and those backends then return NaN; use the default `"Kolassa"`.
- For a definite pair (some `X - beta Y` of one sign, e.g., a positive denominator),
  `RatioSaddlePointApprox` needs `beta` from the user; it does not detect it.

## Related software

- [saddlepoint-expansions](https://github.com/s-broda/saddlepoint-expansions) (Python, also
  on PyPI) by Broda and Kan, a port of the Julia package
  [SaddlepointExpansions.jl](https://github.com/s-broda/SaddlepointExpansions.jl). It
  implements saddle point expansions of arbitrary order for multivariate tail probabilities,
  densities, conditional distributions, ratios and Studentized means, with derivatives from
  automatic differentiation.
- [saddlepoint](https://github.com/godrick/saddlepoint) (R) by Oketch, Fewster and Goodman (2026), a
  framework for saddle point approximations built on cgf operations, including approximate
  likelihood inference.
- [esaddle](https://github.com/mfasiolo/esaddle) (R, on CRAN) by Fasiolo and Wood, the
  extended empirical saddle point density approximation (Fasiolo et al., 2018), which
  estimates a density from a sample of (possibly multivariate) simulated statistics.

What spapprox adds to these: estimating equations and resampling (the multinomial, Dirichlet
and studentized bootstrap, the jackknife, permutation tests) without resampling; the empirical
cgf of a sample; cgf operators (sums, affine maps, marginals, compound sums, mixtures) with a
`Domain` algebra that tracks where each cgf is finite; risk measures and risk contributions
for credit portfolios; and pandas in, pandas out: a Series or DataFrame passed in comes back
with its index.

## References

- Barndorff-Nielsen, O. E. (1986). Inference on full or partial parameters based on the
  standardized signed log likelihood ratio. *Biometrika*, 73, 307-322.
- Booth, J. G. and Butler, R. W. (1990). Randomization distributions and saddlepoint
  approximations in generalized linear models. *Biometrika*, 77, 787-796.
- Broda, S. A. and Kan, R. (2016). On distributions of ratios. *Biometrika*, 103, 205-218.
- Broda, S. A. and Paolella, M. S. (2012). Saddlepoint approximations: a review and some new
  applications. In *Handbook of Computational Statistics*, 2nd ed., Springer, 953-983.
- Butler, R. W. and Wood, A. T. A. (2004). Saddlepoint approximation for moment generating
  functions of truncated random variables. *Annals of Statistics*, 32, 2712-2730.
- Butler, R. W. (2007). *Saddlepoint Approximations with Applications*. Cambridge University
  Press.
- Daniels, H. E. (1983). Saddlepoint approximations for estimating equations. *Biometrika*,
  70, 89-96.
- Easton, G. S. and Ronchetti, E. (1986). General saddlepoint approximations with
  applications to L statistics. *Journal of the American Statistical Association*, 81,
  420-430.
- Fasiolo, M., Wood, S. N., Hartig, F. and Bravington, M. V. (2018). An extended empirical
  saddlepoint approximation for intractable likelihoods. *Electronic Journal of Statistics*,
  12(1), 1544-1578.
- Huang, X., Oosterlee, C. W. and van der Weide, J. A. M. (2007). Higher-order saddlepoint
  approximations in the Vasicek portfolio credit loss model. *Journal of Computational
  Finance*, 11(1), 93-113.
- Imhof, J. P. (1961). Computing the distribution of quadratic forms in normal variables.
  *Biometrika*, 48, 419-426.
- Kolassa, J. E. (1996). Higher-order approximations to conditional distribution functions.
  *Annals of Statistics*, 24, 353-364.
- Kolassa, J. E. (2003). Multivariate saddlepoint tail probability approximations. *Annals
  of Statistics*, 31, 274-286.
- Kolassa, J. E. and Li, J. (2010). Multivariate saddlepoint approximations in tail
  probability and conditional inference. *Bernoulli*, 16, 1191-1207.
- Kuonen, D. (1999). Saddlepoint approximations for distributions of quadratic forms in
  normal variables. *Biometrika*, 86, 929-935.
- Kwok, Y. K. and Zheng, W. (2018). *Saddlepoint Approximation Methods in Financial
  Engineering*. SpringerBriefs in Quantitative Finance, Springer.
- Lugannani, R. and Rice, S. (1980). Saddle point approximation for the distribution of the
  sum of independent random variables. *Advances in Applied Probability*, 12, 475-490.
- Martin, R. (2006). The saddlepoint method and portfolio optionalities. *Risk*, December,
  93-95.
- Oketch, G., Fewster, R. M. and Goodman, J. (2026). A general framework for computation and
  estimation using the saddlepoint approximation.
  [arXiv:2607.17464](https://arxiv.org/abs/2607.17464).
- Skovgaard, I. M. (1987). Saddlepoint expansions for conditional distributions. *Journal of
  Applied Probability*, 24, 875-887.
- Wang, S. (1990a). Saddlepoint approximations for bivariate distributions. *Journal of
  Applied Probability*, 27, 586-597. This is the source of `backend="Wang"`.
- Wang, S. (1990b). Saddlepoint approximations in resampling analysis. *Annals of the
  Institute of Statistical Mathematics*, 42, 115-131. A different paper: the bootstrap
  distribution of a mean, with the first continuity correction (`correction=1`).
- Wood, A. T. A., Booth, J. G., & Butler, R. W. (1993). Saddlepoint approximations to the CDF
  of some statistics with nonnormal limit distributions. *Journal of the American Statistical
  Association*, 88(422), 680-686.

## Citation

If you use `spapprox`, please cite it as described in
[`CITATION.cff`](https://github.com/mvds314/spapprox/blob/main/CITATION.cff).

## Development

Clone the repository and install it in editable mode with all extras:

```bash
git clone https://github.com/mvds314/spapprox.git
cd spapprox
pip install -e ".[all]"
```

Run the tests with `pytest`. The full suite takes about 16 minutes. For routine iteration,
skip the slow tests (about 4 minutes):

```bash
pytest -m "not slow"
```

Install the optional dependencies to test all functionality. Lint with `ruff check .`.

## License

BSD 3-Clause, see [`LICENSE`](https://github.com/mvds314/spapprox/blob/main/LICENSE).
