# Intensity measures

```{admonition} Status
:class: warning
Planned: arrives in Phase 02. Nothing on this page is implemented yet. The equations below are the ones the phase will
implement and verify; they are stated here so the design can be reviewed before the code exists.
```

## Single-degree-of-freedom response

For a ground acceleration $a_g(t)$, the relative displacement $u(t)$ of an oscillator with natural circular frequency
$\omega = 2\pi/T$ and damping ratio $\zeta$ obeys

$$
\ddot u + 2\zeta\omega\,\dot u + \omega^2 u = -a_g(t).
$$

Write $x = (u, \dot u)^\top$. Then $\dot x = \bar A x + b\,(-a_g)$ with
$\bar A = \begin{pmatrix}0 & 1\\ -\omega^2 & -2\zeta\omega\end{pmatrix}$ and $b = (0,1)^\top$.

**Exact piecewise-linear recurrence (Nigam and Jennings).** Assume $a_g$ is linear on each sample interval,
$a_g(t_k+\tau) = a_k + (a_{k+1}-a_k)\,\tau/h$ for $0\le\tau\le h = \Delta t$. The linear system then has the exact
step

$$
x_{k+1} = e^{\bar A h}\,x_k - \int_0^h e^{\bar A (h-\tau)}\,b\,\Big(a_k + \frac{a_{k+1}-a_k}{h}\,\tau\Big)\,d\tau .
$$

The transition matrix $e^{\bar A h}$ and the two integrals have closed forms in $e^{-\zeta\omega h}$ and
$\omega_d = \omega\sqrt{1-\zeta^2}$ (underdamped case). Each is a fixed $2\times 2$ matrix or $2$-vector, so the recurrence
is $x_{k+1} = A x_k + B_0 a_k + B_1 a_{k+1}$ with no time-stepping error beyond the piecewise-linear assumption on the
input. The coefficients will be derived and checked in code against the matrix exponential, not copied from a table.

**Spectral ordinates.** With $S_d(T,\zeta) = \max_k |u_k|$, the pseudo-spectral velocity and acceleration are
$PSV = \omega S_d$ and $PSA = \omega^2 S_d$. Spectral acceleration $Sa(T)$ is $PSA$ at damping $\zeta$.

## Other intensity measures

- **PGA, PGV, PGD.** $\max_k|a_k|$, and the maxima of the integrals of the record (velocity and displacement after
  the processing of {doc}`records_processing`).
- **Arias intensity.** $I_a = \dfrac{\pi}{2 g}\displaystyle\int_0^{T_d} a(t)^2\,dt$, with $g$ the standard gravity
  taken from the reference registry. The discrete version is a sum with the trapezoid or rectangle rule, stated in the
  contract.
- **Significant duration.** With the normalized cumulative energy $E(t) = \int_0^t a^2 \big/ \int_0^{T_d} a^2$, the
  duration $D_{5\text{-}95}$ is the time between $E = 0.05$ and $E = 0.95$ (Trifunac and Brady).
- **Cumulative absolute velocity.** $CAV = \int_0^{T_d}|a(t)|\,dt$.
- **Orientation-independent horizontal measures.** For a horizontal pair rotated through $\theta\in[0^\circ,180^\circ)$,
  $a_\theta = a_1\cos\theta + a_2\sin\theta$ and $Sa_\theta(T)$ is the response of $a_\theta$. RotD50 is the median of
  $Sa_\theta$ over $\theta$ and RotD100 is its maximum (Boore 2010).
- **Average spectral acceleration.** $Sa_{avg} = \big(\prod_{i=1}^{N} Sa(T_i)\big)^{1/N}$, the geometric mean over a
  stated set of periods.
- **Fourier amplitude spectrum.** $|A(f)| = \Delta t\,\big|\sum_k a_k e^{-2\pi i f k\Delta t}\big|$, optionally
  smoothed in $\log f$ with the Konno and Ohmachi window
  $W(f;f_c) = \Big[\dfrac{\sin(b\log_{10}(f/f_c))}{b\log_{10}(f/f_c)}\Big]^4$ and bandwidth parameter $b$.

## Assumptions and validity

- The recurrence is exact for piecewise-linear input. The true ground motion between samples is unknown, so the
  recurrence is exact for the sampled series, not for the continuous earthquake. The interpolation error grows as the
  oscillator period approaches a few sample intervals, so short periods need a fine enough $\Delta t$.
- Underdamped oscillators $0\le\zeta<1$ are assumed. The recurrence reduces to the undamped case at $\zeta = 0$.
- Units: m/s^2 for acceleration, s for period.

## Differentiation modes and non-smooth points

The response is linear in the record, so reverse and forward mode both apply to the amplitudes $a_k$, and the
dependence on $\omega$ and $\zeta$ is smooth. $\max_k|u_k|$ is not differentiable where the maximizing sample changes
or where $|u|$ has a tie; the derivative there is a subgradient, and tests will place evaluation points away from ties.
The median in RotD50 is piecewise smooth with kinks where the ordering of angles changes.

## Limitations

The recurrence assumes a linear elastic oscillator. Inelastic spectra, soil-structure interaction and multi-degree
systems are out of scope.

## References

- Nigam and Jennings, Bull. Seismol. Soc. Am. 59(2), 1969.
- Newmark, J. Eng. Mech. Div. ASCE 85(EM3), 1959.
- Boore, Bull. Seismol. Soc. Am. 100(4), 2010.
- Arias, in Hansen (ed.), Seismic Design for Nuclear Power Plants, MIT Press, 1970.
- Trifunac and Brady, Bull. Seismol. Soc. Am. 65(3), 1975.
- Konno and Ohmachi, Bull. Seismol. Soc. Am. 88(1), 1998.
