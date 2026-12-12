# Fourth derivative tensor of a multivariate cgf

Status: done, as planned after review (see Review at the end).

## Goal

Give `MultivariateCumulantGeneratingFunction` a `d4K`: the rank-4 tensor
`K_ijkl(t) = d^4 K / dt_i dt_j dt_k dt_l`, built and transformed the way `d3K` (the Tressian)
is. Today the only multivariate fourth derivative is
`MultivariateSaddlePointApprox._d4K_central`, a private finite difference of `d3K` inside the
Kolassa (1996) conditional cdf. It can't use an exact tensor, and nothing else can reach it.

After this work the Kolassa backend calls `cgf.d4K`, factories supply exact tensors, and the
algebra carries `d4K` along like the other derivatives. The univariate `d4K` (#65) stays as
it is, and univariate marginals of a multivariate cgf get their `d4K` from the tensor.

Stacked on #67 (branch `feature/mvar-d4k`). One PR.

## `diff.py`

- `Quadressian(TensorDerivative)`: order 4, like `Tressian` is order 3. `TensorDerivative`
  already handles any order and mixed partials, computing one partial per index multiset
  (reviewed: 8e-4 relative error at dim 2, 2e-5 at dim 3, 7 to 67 ms per point).
- `transform_rank4_tensor(T, *A)`: `T_ijkl = sum A_im A_jn A_ko A_lp T_mnop`, one matrix or
  four, vectors meaning diagonal matrices. Same signature as `transform_rank3_tensor`.
- `block_diag_4d(*tensors)`: the rank-4 analogue of `block_diag_3d`, both on a shared
  private helper for any rank.

## `MultivariateCumulantGeneratingFunction`

Mirror `d3K` (cgf_base.py, `d3K`) step by step:

- constructor arguments `d4K=None, d4K0=None` after `domain`, stored as `_d4K` and
  `_d4K0_raw_cache`, documented in the class docstring and its Notes;
- `d4K(t, loc=None, scale=None, fillna=np.nan)`, decorated with `type_wrapper(xloc=1)`:
  `_validate_points(t, scale)`, `_scale_t`, set out-of-domain points to 0 before the raw
  call, push the scale through all four indices (`scale**4` for a scalar,
  `transform_rank4_tensor` for a vector or matrix, including a projection
  `(dim, domain.dim)`; a single point gives `ndim == 4`, a batch `ndim == 5`), then the same
  three `cond` branches as `d3K` for `fillna`;
- `d4K0` (cached in `_d4K0_cache`) and `_d4K0_raw`. The base scale setter already clears
  `_d4K0_cache`, and the names match the univariate class.

### Fallback

When no `d4K` is supplied, chosen lazily on first use by a deterministic rule:

- **findiff backend, and `_d3K` is `None` or a `Tressian`:** a `Quadressian` of `K`.
- **Otherwise:** difference `d3K` (the old `_d4K_central`, moved here and vectorized).

No marker attribute: the reviewer found that most algebra sites wrap `d3K` in a new lambda,
so a marker would be lost, and the rule above needs none. This departs from the univariate
class, which sends a numerical `d3K` to `nd.Derivative(n=4)` of `K`. In several dimensions a
numdifftools fourth derivative would nest three Jacobians, and differencing `d3K` is what
`_d4K_central` does today. The docstring says so.

The difference of `d3K`, per axis `m`:

- five-point central stencil, step `h_m = 1e-3 / sqrt(K_mm(t))` in the standardized variable,
  with `K_mm` the diagonal of `d2K`. This step follows the curvature of `K`, so it is
  scale-invariant and shrinks near a domain edge, where the derivatives blow up. Where
  `K_mm` is not finite and positive, `h_m = 1e-3 max(1, abs(t_m))`;
- where the stencil still leaves the domain (NaN from `d3K`), shrink the step by 10 up to
  four times, then use a one-sided difference;
- symmetrize the result over the four indices.

The reviewer showed that the absolute step `1e-3 max(1, abs(t))` of the first draft is off by
1.5% to 9.7% for quadratic forms with eigenvalues near 10, and that a step scaled to the
domain fixes it to 1e-12. The univariate class caps its step by the distance to a scalar
bound; multivariate domains have linear constraints (`B t < b`, e.g. `bivariate_gamma`), so
the curvature-based step replaces that cap here.

Cost: with only `K` and numdifftools, one `d3K` call takes about 2 s at dim 2, so one `d4K`
about 16 s. Today's `_d4K_central` costs the same, so nothing gets slower, but the fallback
tests that take this path use a cheap `K` and the `slow` marker.

## Algebra

Wherever `d3K` / `d3K0` are passed on, pass `d4K` / `d4K0`:

| Site | `d4K` of the result |
|---|---|
| `+ c`, `* c`, `* vector`, `ldot(matrix)` (copies with new `loc`/`scale`) | forward `_d4K`, `_d4K0_raw_cache` |
| `+ univariate` | `self.d4K(t) + other.d4K(sum(t))` in every entry, with `np.apply_along_axis` as `d3K`; `d4K0` when both are cached |
| `+ multivariate` | sum |
| `mcgf[list]` | `lambda t: self.d4K(t, loc, scale)`; `d4K0[np.ix_(item, item, item, item)]` when cached |
| `mcgf[i]` (univariate result) | `mcgf.d4K(...).squeeze()`; `d4K0` when cached |
| `from_univariate` | univariate `d4K` on the diagonal `i = j = k = l`; new `d4K0` keyword |
| `from_cgfs`, `stack` | `block_diag_4d`, univariate members reshaped to `(1, 1, 1, 1)` (there is no `np.atleast_4d`); new `d4K0` keyword, passed on to `from_univariate` |
| `multivariate_sample_mean` | `times_n(cgf._d4K)` and `cache_times_n(cgf._d4K0_raw_cache)`, with `scale / n` as the other derivatives |

Covered through these sites, with nothing extra to do: `ldot(vector)` (it goes through
`mcgf[i]`), spa.py's `self.cgf[idx]` and `self.cgf.ldot(...)`, and
`EstimatingEquationSaddlePointApprox`, which builds its cgf with `from_univariate`.
`_ConditionalProfile.as_cgf` in spa.py (the profile cgf of the conditional approximations)
gets no exact `d4K`; it uses the fallback. Nothing in `bootstrap.py`, `kl.py` or `mvn.py`
builds a multivariate cgf.

## Exact tensors in the factories

All verified by the review against a difference of the factory's own `d3K` (relative error
1e-8 or better, symmetric to round-off). Each takes `(n, dim)` input, by `np.vectorize` with a
signature or by `...` einsums.

| Factory | `K_ijkl(t)` |
|---|---|
| `multivariate_norm` | 0 |
| `bivariate_gamma` | `6 a0 / (1 - t1 - t2)^4` everywhere (skipped when `a0 = 0`, as `K` does), plus `6 a1 / (1 - t1)^4` at `0000` and `6 a2 / (1 - t2)^4` at `1111` |
| `bivariate_poisson` | `e0` everywhere, plus `e1` at `0000` and `e2` at `1111` (`e` the weighted exponentials of `terms`) |
| `jensen_multivariate_gamma` | `2a (S_il S_lj S_jk S_ki + S_ij S_jl S_lk S_ki + S_ij S_jk S_kl S_li)`, from `dS_ij/dt_l = S_il S_lj` |
| `multinomial` | `n` times the fourth cumulant tensor of the tilted categorical: central fourth moment minus the three pairings of the covariance, over the outcomes `e_1, ..., e_d, 0` with weights `w, 1 - sum w` |
| `multivariate_empirical` | the same formula over the tilted sample: `mu_ijkl - (mu_ij mu_kl + mu_ik mu_jl + mu_il mu_jk)` |
| `multivariate_quadratic_form` | `fourth(G, B, y)` below; `d4K0 = fourth(I, At, a)` |

The quadratic form, with `B_i = G A_i` and `y` as in `derivatives`, which will also return
`G` (derived and verified in review, 2e-13 to 2e-11 for `d = 2..4` with nonzero `b`, `mu`
and `cov`):

```python
def fourth(G, B, y):
    tr4 = np.einsum("...iab,...jbc,...kcd,...lda->...ijkl", B, B, B, B)
    cyc = sum(np.einsum("...ijkl->...i" + "".join(p), tr4)
              for p in itertools.permutations("jkl"))
    W = np.einsum("...pa,qab,...bc,rcd,...sd->...pqrs", y, At, G, At, y)  # y_p^T A_q G A_r y_s
    D = 2 * (np.einsum("...jlik->...ijkl", W) + np.einsum("...ljik->...ijkl", W)
             + np.einsum("...jilk->...ijkl", W) + np.einsum("...jikl->...ijkl", W))
    return 8 * cyc + 2 * (D + np.einsum("...kjil->...ijkl", D) + np.einsum("...jikl->...ijkl", D))
```

It uses `dB_i/dt_l = 2 B_l B_i` and `dy_j/dt_l = 2 (B_l y_j + B_j y_l)`; the trace part is
8 times the sum over the six cyclic orders of `tr(B_i B_j B_k B_l)`.

## Kolassa conditional cdf

`_conditional_invariants` calls `self.cgf.d4K(t)` instead of `self._d4K_central(t)`, which is
removed. The review checked the equivalence: today's code differences the transformed `d3K`
at the transformed `t`; the new one differences in the standardized coordinates and pushes the
scale through. On an `ldot(A)` bivariate gamma they agree to 7e-10, and the old tensor is
asymmetric at 2e-7. Factories with an exact `d4K` shift by `O(h^4)`, harmless at the current
tolerances. With a projection scale (`dim < domain.dim`) the fallback costs
`4 domain.dim` calls of `d3K` instead of `4 dim`.

Coverage: tests/test_spa.py lines ~462-740 and ~957 run in CI; the slow test near line 1413
runs locally before merging.

## Tests (`tests/test_mvar_d4K.py`)

- `Quadressian` against a function with a known fourth derivative tensor, findiff only,
  built inside the test under `skipif(not has_findiff)`, never at module level.
- `transform_rank4_tensor` and `block_diag_4d` against explicit loops.
- Each factory: the exact tensor equals the difference of its exact `d3K` at points inside
  the domain, `t = 0` included, and is symmetric; `d4K0` equals the fourth cumulant tensor
  where it is known (normal, independent stacks, sample cumulants of the empirical cgf). The
  quadratic forms in these tests have eigenvalues near 10, to exercise the scaled step.
- `loc`/`scale`: scalar, vector, matrix and projection scales against `transform_rank4_tensor`
  of the standardized tensor.
- Algebra: every site of the table, including `from_cgfs` with univariate members, and a
  univariate marginal whose `d4K` equals the `[i,i,i,i]` entry (and the univariate factory's
  `d4K` for an independent stack).
- Single point (`ndim == 4`) and batch (`ndim == 5`) evaluation, and `fillna` outside the
  domain.
- Fallbacks: a cgf with only an exact `d3K`; a cgf with only `K` under findiff (gated) and
  under numdifftools (cheap `K`, `slow` marker).
- Kolassa: the existing tests unchanged, plus one comparing `cgf.d4K` with the old
  `_d4K_central`, kept as a test helper.

## Docs and housekeeping

- Docstrings in the LaTeX style.
- `conditional_cdf` docstring: it says the fourth derivative "is computed as a finite
  difference of `d3K`"; now it comes from `cgf.d4K`.
- `docs/conditional_cdf_plan.md` names `_d4K_central`; add a note that it moved.
- Skill: `SKILL.md`; `references/cgf-api.md` (its line saying `ldot`/`__getitem__` give
  `d4K=None` becomes wrong); `references/diff-and-domain.md` (`Quadressian`,
  `transform_rank4_tensor`, `block_diag_4d`); `references/spa-api.md` (Kolassa uses
  `cgf.d4K`).
- `docs/TODO.md`: tick the multivariate `d4K` follow-up of `docs/d4K_plan.md`.
- Version: one past #67's (26.12.8), so 26.12.9, in `pyproject.toml` and `CITATION.cff`. If
  the PRs merge in another order, rebump. CI runs only on PRs into `main`, so this one gets CI
  and the version check once it is retargeted.

## Risks

- Shapes: one more axis than `d3K`'s already intricate handling. The single-point and batch
  tests cover it.
- Cost: a `(n,) + (dim,)*4` tensor grows as `dim^4`; fine for the dimensions in use (2 to 5).
- The curvature-based step is new. If it misbehaves for a cgf with a very flat `K` along
  some axis (`K_mm` near 0), the fallback to the absolute step applies only when `K_mm` is not
  positive. Watch the Kolassa tests.

## Follow-ups

- A second-order multivariate density with the tensor invariants of Kolassa (1996) /
  McCullagh, now that the tensor exists; the existing TODO entry on the second-order
  conditional density.
- Consider the curvature-based step for the univariate fallback as well, for consistency.

## Review

Two reviewers checked the first draft.

- **Mathematics:** every proposed factory tensor matches a five-point difference of the
  factory's own `d3K` to 1e-8 or better, and is symmetric; the scale rule, the sample-mean rule
  and the cumulant-from-central-moments formula are correct. They derived and verified the
  quadratic form tensor above. Finding: a fixed step of `1e-3` is off by up to 10% for large
  quadratic forms, so the fallback step is now scaled to the curvature.
- **Code:** the marker attribute would not survive the algebra; replaced by the deterministic
  rule. Missing sites added (the `d4K0` keywords of `from_univariate` and `from_cgfs`, the
  `(1,)*4` reshape, the `a0 = 0` guard of `bivariate_gamma`), a wrong class name corrected
  (`_ConditionalProfile`), the numdifftools fallback cost noted, the Kolassa equivalence
  confirmed, and the stale docs listed.
