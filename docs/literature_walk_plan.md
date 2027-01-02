# Plan: walk through the literature skills, one by one

Status: proposed. Nothing visited yet.

**Goal.** Visit every skill in `~/Repos/literature_skills/skills` that has to do with spapprox, and
decide per skill what spapprox gains from it. "Nothing" is a good answer.

**What this list is based on.** Each skill's own notes on spapprox, `docs/TODO.md` and a search of the
code (26.12.111). The notes were written against versions 26.12.14 to 26.12.107, so some gaps may be
closed. The proposals are a first guess; the visit decides.

## A visit

1. Read the skill's `SKILL.md`, `progress.md` and `references/implementation/`. Rerun its findings on
   the current `main`; drop what is fixed.
2. Discuss, and pick one or more outcomes:
   - **P** reproduce a table or figure of the paper in `examples/`
   - **E** a new example that is not in the paper
   - **T** a unit test against the paper's or the skill's exact numbers
   - **F** new functionality
   - **B** fix a bug, **D** fix a docstring or document
   - **-** nothing
3. Small outcomes (T, B, D) of neighbouring visits share a pull request. An F gets its own, with its own
   plan in `docs/` if it is large.
4. Tick the box here and write the decision behind it, also when it is "nothing". Update the matching
   line in `docs/TODO.md`. A mistake in a skill goes to the `literature_skills` repository.

Rules of thumb:

- P only if the example shows a use that `examples/` lacks. Otherwise T: a few numbers from the table.
- F only if a second skill or a real use wants it too, or if it is a few lines.
- An example must run in seconds; `tests/test_examples.py` runs them all.

## Order

The routes are roughly in order of expected gain. Within a route, skills that build on each other are
adjacent. Bold marks the visits that I expect to matter most.

### Route 1. Tail expectations and option prices

One missing piece, `E[(X - K)^+]`, came back in most of these. It is `expected_excess` since 26.12.120.

- [ ] **`huang-spa-expectations`**: F `E[(X - K)^+]`, also for a lattice: done, `expected_excess`, with a CDO test; P the CDO table
- [x] **`rogers-option-prices`**: F an exponential tilt of a cgf (`K(t + s) - K(s)`, with its domain): done, `cgf.tilt(s)`, with a test on six prices of Table 1; P option prices as two tails: done, `example_option_prices.py` (Tables 1, 3 and 5)
- [x] `glasserman-affine-jumps`: E a Heston price from a cgf known only through ODEs: done, `example_heston.py`
- [x] **`wood-nonnormal-base`**: F a chi-square or inverse Gaussian base in the cdf: done, `backend="auto"`, TODO item 102. Conditional cdfs with a base: not done
- [ ] `zhang-tail-expectations`: F the same bases for `E[(X - K)^+]`; only after the previous visit
- [ ] `broda-expected-shortfall`: F `expected_shortfall` for `MarginalSaddlePointApprox` (heavy tails, Student's t); P
- [ ] `aitsahalia-hawkes-risk`: E short-horizon jump risk with the atom at zero split off
- [ ] `kwok-saddlepoint-finance`: mostly done (three examples); T what the visits above leave

### Route 2. Credit portfolios

- [ ] **`gordy-creditrisk-plus`**: B quantiles depend on the unit of money, and a scale of 1e8 raises (fixed, TODO item 101). D risk contributions are credited to this paper, which has none
- [ ] **`martin-portfolio-theory`**: B `ppf` can return a wrong inner root for uneven portfolios (fixed with `split="auto"`, item 92); F conditional covariances, the systematic part of the shortfall
- [ ] `huang-vasicek-credit`: T a table
- [ ] `huang-var-contribution`: F the double saddle point VaR contribution (11.6% against 11.7% for `order=2`, exact 11.6%; the gap is larger in portfolio B); T Tables 1-4; retest the default number of nodes at 99.99%
- [ ] `huang-beta-regression`: F a random loss given default in `from_vasicek` and `from_gaussian_copula`; E
- [ ] `kim-conditional-expectations`: T `var_contributions(order=2)` against (11); F sensitivities (Section 4) only if wanted
- [ ] `song-intensity-var`: -, or E with a user-written cgf

### Route 3. Insurance, random sums and population processes

- [ ] **`almutairi-random-sums`**: B the cdf of a compound Poisson sum falls below its atom; T the exact values
- [ ] `gatto-peeters-tail-sensitivity`: F the derivative of the tail in the claim rate, next to `compound_sensitivity`; P
- [ ] `gatto-stability-ruin`: done (`RuinProbability.sensitivity`); D one wrong remark in a plan document
- [ ] `gatto-baum-ruin`: done; T a table if missing
- [ ] `butler-analytic-continuation`: F a pole correction for tails (`RuinProbability.lundberg` is the first pole); research
- [ ] `butler-residue-expansions`: the lattice version of the previous one; decide together
- [ ] `butler-tauberian-errors`: T the limiting relative errors, a strong check of the far tails
- [ ] `abd-bivariate-stopped`: T Tables 1-2 with the three backends
- [ ] `alhejaili-truncated-compound`: T Tables 1-2, as above
- [ ] `alhejaili-conditional-compound`: E `P(Y >= y | X = x)` for two compound sums
- [ ] **`davison-birth-death`**: P birth and death rates by maximum likelihood; needs no new cgf (binomial number of geometric families)
- [ ] `renshaw-bivariate-processes`: F a bivariate `truncated_cgf`; only if a second user turns up

### Route 4. Tests by conditioning

Independent variables given their sum: one builder could serve four papers.

- [ ] **`gatto-jamma-conditional`**: F the joint cgf of `(g(X), X)` from a law and a score `g`; P the spacings test
- [ ] `gatto-jamma-spacings`: P or T with that builder
- [ ] `gatto-simplices`: P multinomial, hypergeometric, Polya and Dirichlet statistics with that builder
- [ ] `gatto-symbolic-nonparametric`: T with that builder
- [x] **`wang-finite-population`**: F a cgf for the sum of a sample without replacement: done, `finite_population_sum`; P Table 2: done, `example_finite_population.py`. Studentized mean: not done, see `docs/TODO.md`
- [ ] `butler-multivariate-cdf`: F the probability of a rectangle, for counts with a fixed sum; P the outlier test
- [ ] `good-multinomial-spa`: T; F `delta` in the multivariate `pdf`
- [ ] `mirakhmedov-urn-edgeworth`: T chi-square with many cells
- [ ] `robinson-permutation-tests`: largely done; T the printed levels
- [ ] `daniels-permutation-discussion`: T; B `binomial` overflows at large `|t|` (item 92, fixed)
- [ ] `booth-butler-randomization`: done (five examples)
- [ ] `abd-bivariate-tests`: E a bivariate two-sample permutation test
- [ ] `albers-power-expansion`: E the power of a signed-rank test by averaging saddle point tails
- [ ] `niu-plugin-resampling`: E p-values for a regression with binary outcomes; F negative weights in `bernoulli_portfolio`
- [ ] `xu-bernoulli-trials`: E test and interval for a difference of two proportions

### Route 5. Conditional tails

- [ ] `skovgaard-conditional`: F `tail="upper"` in `conditional_cdf`, which loses digits in small upper tails; T Table 1
- [ ] `yang-near-mean`: F the closed-form limit at the conditional mean, in place of the cubic (item 92, low priority)
- [ ] `jensen-high-dimensional`: B `conditional_cdf` is NaN for badly scaled conditioning values (item 92, fixed)
- [ ] `kolassa-higher-order-conditional`: done (`backend="Kolassa"`); T
- [ ] `kolassa-conditional-algorithms`: F listing a conditional sample space; T
- [ ] `johnson-sparse-glm`: E exact-style logistic regression, the sarcoma data; F weights in `multivariate_empirical`
- [ ] `daniels-binary-discussion`: T; the same model with one covariate
- [ ] `wang-conditional-inference`: F conditioning on a non-linear statistic (phase G in `docs/conditional_cdf_plan.md`)
- [ ] `diciccio-conditional-cdf`: F the general case of the previous one; plan both together (phase 4 of `docs/smooth_function_cdf_plan.md`)
- [ ] `jing-transformed-variables`: F marginal tails for more than two means; same plan

### Route 6. Bootstrap

- [x] **`diciccio-bootstrap-distributions`**: F the cdf of a smooth function of more than two means, e.g. a correlation: done, `SmoothFunctionSaddlePointApprox`, plan in `docs/smooth_function_cdf_plan.md`; P the law school half of Table 1: done, `example_bootstrap_correlation.py`
- [ ] `diciccio-efron-intervals`: F BCa intervals from the saddle point cdf; P the cd4 data
- [ ] `diciccio-double-bootstrap`: F calibrated intervals; needs a fast inner tail
- [ ] `booth-hall-iterated`: background for the previous one
- [ ] `wang-general-bootstrap`: F the author's rule for the damping `b`, as an option of `truncated_cgf`
- [ ] `easton-l-statistics`: E an L-statistic; the warning for kinks is in (item 99)
- [ ] `gatto-general-spa`: T `von_mises_cumulants` on the probit example; D cite the paper
- [ ] `ohman-estimated-spa`: T the error rates with an estimated cgf; F `weibull` cgf
- [ ] `feuerverger-empirical-spa`: F a warning when the empirical cgf is used outside its safe zone
- [ ] `arevalillo-empirical-quantiles`: T a few quantiles
- [ ] `spady-regression-spa`: E least absolute deviations in regression, one parameter
- [ ] `jeong-maddala-econometrics`: E residual and wild bootstrap of a regression slope; F unequal weights in `univariate_empirical`
- [ ] `gigli-efficient-bootstrap`: -, or F control variates
- [ ] `young-daniels-bias`: E how far a bootstrap tail is off on average
- [ ] `davison-bootstrap-likelihoods`: E a likelihood without a model, from the bootstrap density
- [ ] `kuonen-studentized-mestimates`: done; the coverage study with the random count is open
- [ ] `kuonen-computer-intensive`: done (`example_Kuonen2001.py`)
- [ ] `kuonen-bootstrap-distributions`: done; D the 3 interquartile range rule moves with `n` (item 92)
- [ ] `daniels-young-studentized`: done; T
- [ ] `jing-bootstrap-spa`: done; F exact enumeration of small bootstraps, for tests
- [ ] `davison-hinkley-resampling`: done; fix Example 4 in the skill
- [ ] `davison-bootstrap-methods`: T Examples 9.16 to 9.20
- [ ] `canty-davison-implementation`: T Table 1
- [ ] `wang-resampling-spa`: T a table
- [ ] `hinkley-wang-bootstrap-mean`: T; same case as the previous one
- [ ] `booth-expansion-validity`: T Table 4.3
- [ ] `booth-hall-bootstrap`: done (two examples)

### Route 7. Estimating equations and moment conditions

- [ ] `daniels-estimating-equations`: F the density of an estimator with a lattice score, e.g. a sample quantile (item 92); P both tables
- [ ] `field-multivariate-mestimates`: E location and scale of a known law, through the discretized law
- [ ] `field-ronchetti-asymptotics`: T a few exhibits, down to `n = 1`
- [ ] `rocke-parametric-bootstrap`: F the density of a maximum likelihood estimate from its sufficient statistic; E
- [ ] `monti-ronchetti-empirical`: F Owen's empirical likelihood; only with a second user
- [ ] `robinson-multivariate-mestimates`: F a test of several parameters with a chi-square p-value; E
- [ ] `lavecchia-esscher-transport`: F a public Legendre transform `K*(x)`, a few lines, used by the previous test
- [ ] `holcblat-empirical-spa`: E the ESP estimator with `MultivariateEstimatingEquationSaddlePointApprox`
- [ ] `holcblat-esp-asset-pricing`: E risk aversion; combine with the previous one
- [ ] `sowell-empirical-gmm`: F more moments than parameters; D warn about several minima
- [ ] `schennach-betel`: E a posterior without a model; settles the open Bayes question in `TODO.md`
- [ ] `wang-retrospective-sampling`: F strata or case-control weights; only with a user
- [ ] `fasiolo-wood-ees`: done; F gradient, mode and sampling were left out by choice
- [ ] `jeganathan-bootstrap-survival`: E a survival curve as a mixture with an exponential tail

### Route 8. Quadratic forms, ratios and time series

- [ ] **`butler-noncentral-f`**: F `order=2` in the ratio `cdf` for a positive denominator; P
- [ ] `butler-satterthwaite-ratios`: same feature; P intervals for variance ratios
- [ ] `broda-noncentral-t`: F a closed-form noncentral t (now seconds per curve); D one accuracy claim is too broad
- [ ] `broda-paolella-review`: done, except F a second-order density of a ratio
- [ ] `broda-kan-ratios`: done
- [ ] `butler-quadratic-ratios`: far tail fixed (item 93); T the limiting errors
- [ ] `daniels-serial-correlation`: P the lag 1 serial correlation (open in `TODO.md`)
- [ ] `butler-serial-correlograms`: F joint and conditional laws of several ratios; P
- [ ] `butler-lag-order-selection`: E choosing the lag order; needs the previous one. D conditioning on `Q = 0` is not conditioning on the ratios
- [ ] `jiang-spatial-panel`: E the score of a spatial model as a quadratic form
- [ ] `sargan-econometric-edgeworth`: E the instrumental variable estimator as a ratio
- [ ] `lavecchia-frequency-domain`: E Whittle's estimator with `weighted_chi2`
- [ ] `moor-cgf-time-series`: combine with the previous one
- [ ] `cruddas-conditional-likelihood`: -, or T one quadratic form

### Route 9. Distributions

- [x] **`johnson-continuous-vol2`**: F `beta`, the hyperbolic secant and the half logistic (all done). Formulas and test values are in pull request 166
- [ ] **`kotz-multivariate-continuous`**: B `jensen_multivariate_gamma` declares too small a domain, so NaN densities (fixed, TODO item 100); D how to build the multivariate gamma with `ldot`
- [ ] `johnson-continuous-vol1`: done (`loggamma`, `logbeta`, `truncated_gamma`, `gamma_log_ratio`, `chi`)
- [ ] `butler-multivariate-power`: E Wilks' lambda as a sum of `logbeta`s; the noncentral case only if wanted
- [ ] `butler-truncated-mgf`: F truncated counts for the rectangles of route 4
- [ ] `srivastava-generating-functions`: F a generalized Poisson; only if wanted
- [ ] `papapantoleon-copula-fourier`: F the bivariate normal inverse Gaussian; B `"KL"` gives NaN or a negative cdf there
- [ ] `jaworski-copula-tails`: -
- [ ] `davison-mastropietro-mixtures`: E a spike-and-slab posterior with `MixtureSaddlePointApprox`
- [ ] `davison-wang-smoothers`: E what the uncorrected approximation means for discrete data; settles an open `TODO.md` item
- [ ] `beath-regression-mean`: E regression to the mean, short and useful

### Route 10. Likelihood

Decide first, at `goodman-mle-accuracy`, whether likelihood tools belong in spapprox at all. If not, most of
this route is "nothing".

- [ ] **`goodman-mle-accuracy`**: T the MLE error rates; `logpdf` exists now, see `example_likelihood.py`
- [ ] `oketch-saddlepoint-techniques`: F an estimate of the error in the MLE, from the second-order term
- [ ] `barndorff-nielsen-signed-root`: F `r*` for a parameter
- [ ] `barndorff-nielsen-intervals`: F the same for models outside the exponential family
- [ ] `tang-modified-likelihood-root`: `conditional_cdf(backend="BN")` came from here; T
- [ ] `reid-saddlepoint-inference`: P the examples of Sections 5-6
- [ ] `reid-conditioning-roles`: T the reciprocal-link regression
- [ ] `butler-saddlepoint-applications`: go through the chapter tables for untested numbers

### Route 11. The basic formulas

Expected: a test here and there. These papers define what spapprox already does.

- [ ] `daniels-tail-probability`: F the closed-form limit of `order=2` at the mean (open in `TODO.md`); T Table 1
- [ ] `lugannani-rice-tail`: the same limit, (17); F orders past 2 only if wanted
- [ ] `routledge-series-derivative`: F the slope of the cdf as a density that integrates to one
- [ ] `daniels-saddlepoint-density`: T
- [ ] `daniels-exact-spa`: T exact for normal, gamma and inverse Gaussian; D one docstring
- [ ] `goutis-casella-explaining`: D one citation
- [ ] `huzurbazar-practical-spa`: D one docstring; the logistic is a difference of `loggamma`s
- [ ] `paolella-saddlepoint`: E one from Chapter 5 or 10 (open in `TODO.md`)
- [ ] `jin-robinson-endpoints`: F the probability at the end of a lattice, NaN now
- [ ] `joutard-endpoint-comparison`: B `cdf(delta=)` at the lower end is not exact (item 92); with the previous one
- [ ] `jensen-saddlepoint-theory`: T Table 10.3.3
- [ ] `kolassa-series-approximation`: D two docstring titles
- [ ] `kolassa-spa-introduction`: -
- [ ] `alhejaili-spa-review`: done (see `TODO.md`)
- [ ] `barndorff-nielsen-cox-edgeworth`: done (example)

### Route 12. Multivariate cdf

- [ ] `wang-bivariate-spa`: done; D `"Wang"` is not accurate far in the upper tail (item 92)
- [ ] `wu-multivariate-inference`: T; the same fault of `"Wang"`
- [ ] `li-multivariate-spa`: T Table 5.2, where `"KL"` is 2.6-5.5% low
- [ ] `kolassa-multivariate-tail`: T a table
- [ ] `kolassa-multivariate-cdf`: done (example)
- [ ] `anade-random-vectors`: F an error bound; only if wanted
- [ ] `tang-high-dimensional`: determinant bug fixed (item 88); T model B

### Route 13. Background

I expect "nothing" for all of these. Tick them off in one sitting.

- [ ] `amayo-saddlepoint-filter`
- [ ] `barndorff-nielsen-cumulants`
- [ ] `bhattacharya-normal-approximation`
- [ ] `comon-tensors-introduction`
- [ ] `knight-cgf-estimation`
- [ ] `kolassa-posterior-edgeworth`
- [ ] `lando-generating-functions`
- [ ] `linder-mgf-normal`
- [ ] `mccullagh-cumulants-polynomials`: D two wrong years (item 92)
- [ ] `mccullagh-tensor-methods`: D as the previous one
- [ ] `nakamura-empirical-pgf`
- [ ] `petrov-independent-sums`
- [ ] `pistone-finitely-generated`

## Left out

The skills on trading, transaction costs, asset pricing, negotiation, writing and productivity, and the
index `literature-index`. None of them mentions spapprox.
