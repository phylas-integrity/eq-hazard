# Probabilistic seismic hazard analysis

```{admonition} Status
:class: warning
Planned: arrives in Phase 05. Nothing on this page is implemented yet. The equations are those the phase will
implement and verify against closed forms and published benchmark problems.
```

## The hazard integral

For a source $i$ with rate $\nu_i$ of events above the minimum magnitude, magnitude density $f_{M}(m)$ and distance
density $f_{R}(r\mid m)$, the annual rate of exceeding an intensity level $x$ at the site is (Cornell 1968)

$$
\lambda(x) = \sum_i \nu_i \int\!\!\int P\big[IM > x \mid m, r\big]\, f_{M,i}(m)\, f_{R,i}(r\mid m)\; dm\, dr,
$$

where, for a lognormal ground-motion model with median $\exp\mu(m,r)$ and standard deviation $\sigma$,

$$
P\big[IM > x \mid m, r\big] = 1 - \Phi\!\left(\frac{\ln x - \mu(m,r)}{\sigma}\right).
$$

Under the Poisson occurrence model the probability of at least one exceedance in $t$ years is $1-e^{-\lambda t}$. A
target probability $P$ in $t$ years therefore corresponds to the annual rate $\lambda = -\ln(1-P)/t$ and the return
period $1/\lambda$.

## Closed-form check (Cornell)

If the hazard of the median ground motion is a power law, $\lambda_0(x) = k_0 x^{-k}$, and the scatter about the median
is lognormal with standard deviation $\sigma$ of $\ln x$, then integrating over the scatter gives

$$
\lambda(x) = k_0\,x^{-k}\,\exp\!\big(\tfrac12 k^2\sigma^2\big).
$$

This is the check the numerical integration will be compared with, together with the published PSHA code-verification
problem sets.

## Hazard curves, uniform hazard spectra and deaggregation

- **Hazard curve.** $\lambda(x)$ on a grid of $x$ values, one curve per intensity measure and period.
- **Uniform hazard spectrum.** For a target rate $\lambda^*$, solve $\lambda_T(x_T) = \lambda^*$ for each period $T$ and
  plot $x_T$ against $T$. Each ordinate comes from a different combination of sources, so the spectrum is not the
  response of a single event.
- **Deaggregation.** The contribution of magnitude $m$, distance $r$ and residual $\varepsilon$ to the exceedance of
  $x$ is the integrand of the hazard integral divided by $\lambda(x)$, so the contributions sum to one.

## Logic trees

Epistemic alternatives (ground-motion model, magnitude-frequency parameters, maximum magnitude) are weighted branches.
With weights $w_b$ summing to one, the mean hazard is $\bar\lambda(x) = \sum_b w_b\lambda_b(x)$. Fractiles are taken
over the branch curves at each $x$.

## Assumptions and validity

- Poisson occurrence in time, independent sources and independent events.
- The integration domains are truncated in magnitude and, for the residual, in $\varepsilon$ when the model specifies
  it. The truncation changes the result and is recorded with it.
- Numerical quadrature error is checked by refinement and compared with the closed form where one exists.

## Differentiation modes and non-smooth points

The integrand is smooth in the ground-motion model parameters and in $x$, so reverse and forward mode both apply. The
uniform hazard ordinate is defined implicitly by $\lambda_T(x_T)=\lambda^*$, so its derivative follows from the
implicit function theorem, $\partial x_T/\partial\theta = -(\partial\lambda/\partial\theta)\big/(\partial\lambda/\partial x)$,
without differentiating through the solver iterations. Non-smooth points arise from truncation limits, from distance
kinks at the rupture edge and from hinges in the ground-motion model.

## Limitations

No site-response convolution beyond what the ground-motion model includes. Time-dependent and clustered occurrence
models are not part of the first implementation.

## References

- Cornell, Bull. Seismol. Soc. Am. 58(5), 1968.
- Thomas, Wong and Abrahamson, PEER Report 2010/106.
- Hale, Abrahamson and Bozorgnia, PEER report on PSHA code verification, 2018.
