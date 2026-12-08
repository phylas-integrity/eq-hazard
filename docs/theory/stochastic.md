# Stochastic ground-motion simulation

```{admonition} Status
:class: warning
Planned: arrives in Phase 08. Nothing on this page is implemented yet. Every motion this phase produces will be tagged
`SYNTHETIC_STOCHASTIC` and will never be presented as measured.
```

## Stochastic point-source method

The method (Boore 2003) builds the Fourier amplitude spectrum of acceleration at a site as a product of source, path
and site terms, attaches a random phase through a windowed white-noise sample, and transforms back to the time domain.

**Source.** For an $\omega^{2}$ source with seismic moment $M_0$ and corner frequency $f_c$, the acceleration source
spectrum is

$$
S(f) = \frac{M_0\,(2\pi f)^2}{1 + (f/f_c)^2}.
$$

The corner frequency follows from the stress parameter $\Delta\sigma$ and the shear-wave velocity $\beta$ at the source,
$f_c = 4.9\times 10^{6}\,\beta\,(\Delta\sigma/M_0)^{1/3}$ with $\beta$ in km/s, $\Delta\sigma$ in bars and $M_0$ in
dyne cm (Boore 2003). The moment is tied to magnitude through the Hanks and Kanamori definition ({doc}`sources`).

**Path.** Geometric spreading $G(R)$ (for example $1/R$ for body waves) and anelastic attenuation
$\exp\!\big(-\pi f R/(Q(f)\,\beta)\big)$ with quality factor $Q(f)$.

**Site.** Amplification from a velocity profile, and diminution $\exp(-\pi\kappa_0 f)$ with $\kappa_0$ a site parameter.

## Random vibration theory

Instead of simulating many time series, the peak of the motion can be estimated from the spectrum. By Parseval's
theorem, the root-mean-square acceleration over a duration $T_{gm}$ is

$$
a_{rms}^2 = \frac{2}{T_{gm}}\int_0^\infty |A(f)|^2\,df,
$$

and the expected peak is $a_{max} = pf\;a_{rms}$ with a peak factor $pf$ that depends on the number of zero crossings
(Cartwright and Longuet-Higgins 1956). For a large number of extrema $N_e$ the peak factor is approximately
$\sqrt{2\ln N_e} + 0.5772/\sqrt{2\ln N_e}$, which is inaccurate for small $N_e$. Boore and Joyner (1997) give the treatment of duration for oscillator
response.

## Site-based nonstationary model

Rezaeian and Der Kiureghian (2008, 2010) model an acceleration record as a modulated, filtered white noise whose
modulating function, filter frequency and damping vary in time, with parameters fitted to recorded motions and
regressed on magnitude, distance and site conditions. Batch generation draws parameter sets from the fitted
distribution and the white noise from a seeded generator.

## Assumptions and validity

- The point-source method is an ensemble statement: individual realizations scatter about the spectrum.
- Each parameter (stress parameter, $Q$, $\kappa_0$, duration model) is an input with its source cited in the registry;
  none is invented here.
- The output is a synthetic motion. Statistical agreement with an empirical ground-motion model is a diagnostic
  comparison and is never used to tune the simulation parameters.

## Differentiation modes and non-smooth points

Given fixed random numbers, the motion is smooth in the physical parameters through the spectrum, and reverse mode
gives gradients by reparameterization. Random seeds are not differentiated. The peak factor and the duration window
introduce kinks where their definitions switch regime.

## Limitations

Single-station, single-scenario simulation; no wave-propagation physics (that is the role of the physics-based
generators of a later phase). Realizations depend on the seed, which is recorded in the configuration hash.

## References

- Boore, Pure Appl. Geophys. 160, 2003, doi:10.1007/PL00012553
- Boore and Joyner, Bull. Seismol. Soc. Am. 87(2), 1997.
- Cartwright and Longuet-Higgins, Proc. R. Soc. Lond. A 237, 1956.
- Rezaeian and Der Kiureghian, Earthquake Eng. Struct. Dyn. 37(13), 2008.
- Rezaeian and Der Kiureghian, Earthquake Eng. Struct. Dyn. 39(10), 2010.
