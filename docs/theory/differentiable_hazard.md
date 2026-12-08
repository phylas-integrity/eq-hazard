# Differentiable hazard

```{admonition} Status
:class: warning
Planned: arrives in Phase 09. Nothing on this page is implemented yet. It states the identities the phase will use and
test against.
```

## Gradients of hazard

The hazard rate $\lambda(x;\theta)$ of {doc}`psha` depends on parameters $\theta$ (ground-motion model terms,
magnitude-frequency parameters, rates). Because the integrand is smooth in $\theta$, $\nabla_\theta\lambda$ is obtained
by reverse-mode differentiation through the quadrature. For derived quantities defined implicitly, such as the
uniform hazard ordinate $x^*$ with $\lambda(x^*;\theta)=\lambda^*$, the implicit function theorem gives

$$
\frac{\partial x^*}{\partial\theta} = -\frac{\partial\lambda/\partial\theta}{\partial\lambda/\partial x}\Big|_{x=x^*},
$$

so the backward pass needs one linear solve and does not unroll the root-finder iterations.

**Closed-form check.** For the power-law hazard with lognormal scatter of {doc}`psha`,
$\lambda = k_0 x^{-k} e^{k^2\sigma^2/2}$, so $\partial\lambda/\partial k_0 = \lambda/k_0$,
$\partial\lambda/\partial\sigma = k^2\sigma\,\lambda$ and $\partial\lambda/\partial x = -k\lambda/x$. Automatic
differentiation of the numerical hazard must reproduce these to quadrature accuracy.

## Logic-tree Monte Carlo and fractiles

Sampling branches by weight gives an unbiased Monte Carlo estimate of the mean hazard, with standard error
$s/\sqrt{n}$ for sample standard deviation $s$ and $n$ draws. Fractiles are estimated from the sorted branch values. The
sorting operation has a gradient with respect to the values almost everywhere (a permutation of the inputs) and none
at ties.

## Laplace approximation

For an integral of the form $\int e^{-n h(\theta)}d\theta$ with a unique interior minimum $\theta^*$ of $h$ and Hessian
$H = \nabla^2 h(\theta^*)$ positive definite, in $d$ dimensions,

$$
\int e^{-n h(\theta)}\,d\theta \;\approx\; e^{-n h(\theta^*)}\left(\frac{2\pi}{n}\right)^{d/2}\det(H)^{-1/2}.
$$

The planned use is an approximate posterior over model parameters when exact marginalization is too costly. The
approximation is accurate only where the posterior is close to normal.

## Coverage testing

A procedure that reports an interval with nominal level $1-\alpha$ is checked by simulation. Parameters are drawn from a
known distribution, data are simulated, the interval is computed, and the fraction of intervals that contain the truth
estimates the achieved coverage. The binomial standard error of that fraction decides whether it is compatible with the
nominal level.

## Assumptions and validity

- Gradients are validated by comparison with finite differences and with the closed forms above, at stated tolerances.
- Reverse mode through a quadrature costs memory proportional to the number of nodes; checkpointing is a design option.

## Differentiation modes and non-smooth points

Both forward and reverse mode apply to the smooth parts. Non-smooth points: truncation limits of the magnitude and
residual integrals, distance kinks at the rupture edge, hinges in the ground-motion model, ties in fractile sorting, and
the discrete choice of records in {doc}`selection`.

## Limitations

Gradients describe the numerical model, not the physics. A gradient that is large where the model has a hinge says
something about the functional form, not about the earth.

## References

- Cornell, Bull. Seismol. Soc. Am. 58(5), 1968 (closed-form check for gradients).
