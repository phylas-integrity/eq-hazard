# Seismic sources

```{admonition} Status
:class: warning
Planned: arrives in Phase 04. Nothing on this page is implemented yet. Empirical scaling relations are listed by
citation only; their coefficients will come from the verified reference registry and are not reproduced here.
```

## Moment and moment magnitude

The scalar seismic moment of a rupture of area $A$ with mean slip $D$ in a medium of shear modulus $\mu$ is
$M_0 = \mu A D$ (N m). The moment magnitude is defined by Hanks and Kanamori (1979) as

$$
M_w = \tfrac{2}{3}\big(\log_{10} M_0 - 9.05\big) \quad (M_0 \text{ in N m}),
\qquad\text{equivalently}\qquad
M_w = \tfrac{2}{3}\log_{10} M_0 - 10.7 \quad (M_0 \text{ in dyne cm}).
$$

The inverse is $M_0 = 10^{\,1.5 M_w + 9.05}$ N m. The two forms are the same relation in different units, and a test
will check that they agree to round-off.

## Rupture geometry and distance metrics

A planar rupture is described by its top-edge depth, dip, strike, length and down-dip width. Given a site, the
distances used by ground-motion models are:

- $R_{rup}$: the shortest distance from the site to the rupture surface.
- $R_{JB}$: the shortest horizontal distance from the site to the surface projection of the rupture.
- $R_x$: the horizontal distance from the site to the top edge of the rupture, measured perpendicular to strike, positive
  on the hanging-wall side.
- $Z_{tor}$ and the hypocentral depth as further rupture parameters.

For a point on the rupture plane these are Euclidean distances and are computed exactly. For area and fault sources the
distance distribution over the rupture is integrated numerically.

## Magnitude-frequency distributions

**Gutenberg-Richter with truncation.** The cumulative rate of events with magnitude at least $m$ is
$\log_{10}\nu(m) = a - b\,m$. With $\beta = b\ln 10$, truncation to $[m_{min}, m_{max}]$ gives the density

$$
f_M(m) = \frac{\beta\,e^{-\beta(m-m_{min})}}{1-e^{-\beta(m_{max}-m_{min})}},\qquad m_{min}\le m\le m_{max},
$$

and the exceedance rate

$$
\nu(m) = \nu(m_{min})\,\frac{e^{-\beta(m-m_{min})}-e^{-\beta(m_{max}-m_{min})}}{1-e^{-\beta(m_{max}-m_{min})}} .
$$

**Characteristic and maximum-moment models.** Youngs and Coppersmith (1985) combine an exponential part with a
characteristic peak near $m_{max}$. The planned implementation takes the shape from the paper and checks the moment
rate against the seismic moment budget of the source, $\dot M_0 = \mu A \dot s$ with slip rate $\dot s$.

## Source types

Point, area and fault sources, each with an occurrence model. Occurrences are Poisson in time: the probability of at
least one event in time $t$ at rate $\nu$ is $1-e^{-\nu t}$.

## Assumptions and validity

- The Poisson assumption ignores clustering and the elastic-rebound memory of large fault ruptures.
- Magnitude-frequency parameters are inputs. The library does not estimate regional activity rates.
- Empirical scaling relations of magnitude with area or length hold only within the magnitude and mechanism ranges of
  the data they were fitted to.

## Differentiation modes and non-smooth points

The Gutenberg-Richter density and rate are smooth in $b$, $a$ and the truncation limits. Distances are smooth except
where the nearest point on the rupture switches between an edge and the interior (a kink in $R_{rup}$ and $R_{JB}$).
Truncation limits make the rate piecewise in $m$.

## Limitations

Planar ruptures only in the first implementation; segmented and curved faults are deferred.

## References

- Hanks and Kanamori, J. Geophys. Res. 84(B5), 1979, doi:10.1029/JB084iB05p02348
- Wells and Coppersmith, Bull. Seismol. Soc. Am. 84(4), 1994.
- Leonard, Bull. Seismol. Soc. Am. 100(5A), 2010.
- Youngs and Coppersmith, Bull. Seismol. Soc. Am. 75(4), 1985.
