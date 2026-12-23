# Reproducing Kuonen (2001)

Kuonen (2001), "Computer-intensive statistical methods: saddlepoint approximations with
applications in bootstrap and robust inference", EPFL thesis 2449.
`examples/example_Kuonen2001.py` prints our values next to the thesis;
`tests/test_kuonen2001.py` pins Table 3.5 and Chapter 4.

| Table | Content | Result |
|---|---|---|
| 3.2-3.4 | 18 quadratic forms | done before, see `docs/quadratic_forms_plan.md` |
| 3.5 | test for no effect, Great Barrier Reef | matches; his saddle point errors lack their sign |
| 3.6, 3.7 | power of that test | checked for `h = 5`; not the power, but one minus the level |
| 3.8 | test for linearity | Pearson matches; the other two only with a transposed Cholesky factor |
| 4.2 | quantiles for 2 and 3 coupons | match, but for two quantiles at a tie, see below |
| 4.3-4.5 | coupon collector | match; the exact 97.5% quantiles are 0.03-0.05% too high |
| 7.3 | Huber's estimates at skewed distributions | match within his simulation error |
| 7.4 | coverage | mean matches for normal and t data; the rest below |
| 7.5 | interval lengths | normal, `n = 40` only, see below |

Not covered: the figures of Chapters 5 and 6 (they have no printed values to compare with, and
their methods have examples), the radiocarbon data (Figure 3.7), and the slash and folded t7 rows
of Table 7.5.

## Data

The Great Barrier Reef data (Poiner et al. 1997; Bowman and Azzalini 1997) are from
[OzDASL](http://www.statsci.org/data/oz/reef.html), which permits free use of its material and
asks for an acknowledgement. The R package `sm` has the same 155 rows as `trawl`; its scripts
`trw_nesg.q` and `trw_lfsg.q` define the subsamples, both from the closed zone:
1993 with known depth for Section 3.5.1, and 1992 for Section 3.5.2, 42 observations each.

## Table 3.8: the transposed Cholesky factor

Under the hypothesis the residuals are `N(0, sigma^2 V)`, `V = I - P = L L^T`, so
`P(e^T U e > 0)` depends on the eigenvalues of `L^T U L` (equal to those of `V U V`). The thesis
prints 0.02006 for `h = 0.2`; the correct value is 0.00259, which simulation confirms (0.00253
from 400,000 draws). With `L U L^T` we get his saddle point column to all printed digits and his
exact column within 1e-5, for all ten values of `h`. `L U L^T` even depends on the order of the
observations; the match is for the order of the `sm` package. Pearson's approximation uses the
traces of `(U V)^r`, so it does not see the error. The thesis finds Pearson too low for large
`h`; it is, but by a factor 2.5 instead of 20, and at `h = 0.02` to `0.14` it is too high.

## Tables 3.6 and 3.7: not the power

The tables give 0.93-0.96 for all `h` and `eta`. The power of the test at 5%, with data
`m(x_i) + eta eps_i` as described, is for `h = 5`: 0.06, 0.12, 0.38, 0.95 and 1.00 for
`eta = 4, 2, 1, 0.5, 0.25`. The tables fit the fraction of samples *without* an effect for which
the test does *not* reject, 0.95 whatever `eta`.

## Tables 4.2 and 4.5

- For two coupons the exact cdf equals 0.5 at `w = 2` and 0.75 at `w = 3`. The saddle point cdf
  is 0.491 and 0.743 there, so its quantiles are 3 and 4. The thesis lists 2 and 3.
- The exact 97.5% quantiles are too high for all four `n`, e.g. 19,093 instead of 19,084. The
  exact cdf at his values is 0.9751. The other three levels match.
- Three saddle point quantiles for 24,310 and 92,378 coupons differ by 2 or 3 draws, the accuracy
  of his optimizer.

## Table 7.4: coverage

The example uses Temme's approximation, as the thesis does, and `count="fixed"` for proposal 2;
its docstring has the results for 1000 samples. To separate the approximation from the statistic
we also ran a Monte Carlo bootstrap (999 resamples, 1000 samples), here at nominal 90%:

| data, `n` | Hub, thesis | full | (6.4.4) | Hubmad, thesis | full | (6.4.9) | Hp2, thesis | full | count fixed |
|---|---|---|---|---|---|---|---|---|---|
| normal, 20 | 86.8 | 92.0 | 88.9 | 83.2 | 90.9 | 87.6 | 90.5 | 94.0 | 92.6 |
| normal, 40 | 90.6 | 90.4 | 88.5 | 88.1 | 89.9 | 88.3 | 89.6 | 90.6 | 90.6 |
| t3, 10 | 87.5 | 91.0 | 86.4 | 85.8 | 88.0 | 81.8 | 90.9 | 93.6 | 90.9 |
| t3, 15 | 88.8 | 88.2 | 85.9 | 86.5 | 87.1 | 82.6 | 89.3 | 91.1 | 90.7 |
| t5, 20 | 85.9 | 90.7 | 88.0 | 87.7 | 89.2 | 87.2 | 91.4 | 91.8 | 90.7 |
| t5, 40 | 86.8 | 87.5 | 85.9 | 88.7 | 87.3 | 85.5 | 89.9 | 88.4 | 87.8 |
| mixture, 20 | 85.6 | 89.7 | 87.3 | 87.1 | 81.0 | 77.4 | 89.9 | 73.5 | 71.7 |
| mixture, 40 | 87.9 | 86.2 | 84.3 | 88.3 | 77.2 | 75.3 | 89.4 | 75.0 | 72.4 |

- **Hub and Hubmad.** The estimating equations (6.4.4) and (6.4.9) sum `psi_k^2` over the original
  data at the resample's estimate, instead of over the resample, as the statistics (6.4.3) and
  (6.4.8) do. The columns (6.4.4) and (6.4.9) resample that version. It costs 2 to 6 points of
  coverage, so it can explain why the thesis finds too low a coverage for these two. The match
  per row is loose. We could not run his equations as a saddle point approximation: at `z = 0`
  the second one vanishes for every observation at `s = theta_0`, so the density is singular.
- **Proposal 2.** Temme's approximation covers 3 points less than the thesis for t3 at 90%, about
  twice the standard error of the difference. The Monte Carlo bootstrap with the count fixed
  agrees with the thesis there. This fits the error of Temme at the kinks of `psi_k`, see
  `docs/studentized_bootstrap_plan.md`.
- **Mixture.** `0.8 N(0, 1) + 0.2 N(10, 1)` remains unexplained, for the mean too: 95 against 84.
  The thesis calls it symmetric with `theta_0 = 0`. A symmetric mixture with `N(0, 10)` or
  `N(0, 100)` instead gives 87.1 and 77.6 for the mean at `n = 20`, on both sides of the thesis,
  but neither fits all four statistics.

## Table 7.5: interval lengths

Mean length of the 95% interval for normal data, `n = 40`, by a Monte Carlo bootstrap (1999
resamples, 600 samples, standard errors 0.003-0.004):

| | thesis | full statistic | (6.4.4), (6.4.9) or count fixed |
|---|---|---|---|
| mean | 0.6444 | 0.6345 | |
| Hub | 0.6264 | 0.6568 | 0.6163 |
| Hubmad | 0.6195 | 0.6465 | 0.6072 |
| Hp2 | 0.6732 | 0.6757 | 0.6715 |

The saddle point intervals of the mean have length 0.637 (200 samples). Hub and Hubmad are
shorter than the mean's interval by 0.018 and 0.025 in the thesis; with his equations we get 0.018
and 0.027, while the full statistics give longer intervals, by 0.022 and 0.012. So his
conclusion that the MAD-scaled interval is the shortest for normal data follows from these
equations. With the variance of the resample, the mean has the shortest interval.
