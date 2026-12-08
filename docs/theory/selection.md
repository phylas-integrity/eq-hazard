# Record selection

```{admonition} Status
:class: warning
Planned: arrives in Phase 07. Nothing on this page is implemented yet. It states the equations and the algorithm
structure the phase will implement.
```

## Amplitude scaling

Given a candidate record with log spectral ordinates $\ln Sa_j$ at periods $T_j$, a target with log ordinates $\ln S^*_j$
and nonnegative period weights $w_j$, the scale factor $s>0$ that minimizes the weighted squared misfit in log space,

$$
\min_s \sum_j w_j\big(\ln s + \ln Sa_j - \ln S^*_j\big)^2,
$$

is available in closed form:

$$
\ln s^\star = \frac{\sum_j w_j\,(\ln S^*_j - \ln Sa_j)}{\sum_j w_j}.
$$

The resulting misfit is the selection score of that record. Scaling changes provenance: a `MEASURED` record becomes
`SCALED_MEASURED` ({doc}`records_processing`).

## Selection against a target distribution

The selection problem is to choose $N$ records from a database whose scaled spectra reproduce a target distribution
(mean and variability), not only a target mean.

1. Draw $N$ target spectra from the multivariate lognormal conditional distribution of {doc}`target_spectra`.
2. For each draw, choose the database record (scaled by $s^\star$) with the smallest misfit.
3. Greedy improvement: replace one chosen record at a time by the candidate that most reduces a statistic of the
   mismatch between the suite and the target distribution (Jayaram, Lin and Baker 2011). A computationally cheaper
   variant evaluates candidates in a stated order (Baker and Lee 2018).

## Constraints

Admissible candidates can be restricted by attributes such as magnitude, distance, $V_{S30}$ and a maximum allowed scale
factor. Constraints are applied before scoring. A selection that is empty after constraints is an error, not a
silent fallback.

## Assumptions and validity

- The scale factor applies to the whole record and leaves its frequency content unchanged. Large factors distort the
  link between amplitude and the record's magnitude and distance, which is why a limit is a constraint.
- The target distribution is only as good as the ground-motion and correlation models behind it.
- The database is an input. The library never invents records; synthetic motions in a suite keep their synthetic tag,
  and a suite reports its provenance mix.

## Differentiation modes and non-smooth points

Selection is discrete and has no gradient with respect to the choice of records. For a fixed selection, the scale
factor, the misfit and the suite statistics are smooth in the spectra, the weights and the target parameters, so they
can be differentiated in both modes. Ties in the minimization step make the selection piecewise constant in the target.

## Limitations

Greedy selection is not guaranteed to reach the global optimum. Results depend on the random draw in step 1, so the
seed is part of the configuration.

## References

- Jayaram, Lin and Baker, Earthquake Spectra 27(3), 2011.
- Baker and Lee, J. Earthquake Eng. 22(sup1), 2018.
