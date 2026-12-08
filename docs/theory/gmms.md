# Ground-motion models

```{admonition} Status
:class: warning
Planned: arrives in Phase 03. Nothing on this page is implemented yet. No model coefficient or table appears here or
anywhere in the documentation: when the phase lands, each coefficient will be read from the verified reference registry
and a coefficient that is not verified will raise `UnverifiedReference`.
```

## Structure of a ground-motion model

A ground-motion model (GMM) predicts the distribution of an intensity measure $Y$ (for example $Sa(T)$) given a
rupture and a site. All five models planned for this phase are lognormal:

$$
\ln Y_{ij} = \mu(M, R, V_{S30}, \dots; T) + \tau(T)\,\eta_i + \phi(T)\,\varepsilon_{ij},
$$

with $\eta_i, \varepsilon_{ij}$ independent standard normal variables for event $i$ and record $j$. The median
$\exp\mu$ is a function of magnitude $M$, source-to-site distance $R$ (the distance metric differs between models), the
site's $V_{S30}$ and further rupture and site terms. The total standard deviation is $\sigma = \sqrt{\tau^2+\phi^2}$.
The standardized residual of an observed value $y$ is $\varepsilon = (\ln y - \mu)/\sigma$, and the exceedance
probability is

$$
P(Y > y) = 1 - \Phi\!\left(\frac{\ln y - \mu}{\sigma}\right),
$$

with $\Phi$ the standard normal distribution function.

## The models

The phase targets the NGA-West2 shallow-crustal models of Abrahamson, Silva and Kamai (ASK14), Boore, Stewart, Seyhan
and Atkinson (BSSA14), Campbell and Bozorgnia (CB14), Chiou and Youngs (CY14) and Idriss (I14). Each has its own
functional form, distance metric, site term and validity range; those forms are taken from the papers and are checked
against independent implementations. This page does not restate them.

## Spectral correlation

Joint distributions across periods need the correlation $\rho(T_1,T_2)$ of the residuals. The planned model is the
empirical correlation of Baker and Jayaram (2008), implemented from the published table through the reference registry.
Given $\rho$, the covariance of $\ln Sa(T_i)$ is $\Sigma_{ij} = \rho(T_i,T_j)\,\sigma_i\sigma_j$.

## Logic trees

Epistemic uncertainty in the choice of model is represented by a weighted set. For branch weights $w_b\ge 0$ with
$\sum_b w_b = 1$, the mean exceedance probability is $\sum_b w_b P_b(Y>y)$. The mixture of lognormals is not itself
lognormal, so fractiles are computed on the branch results and not on a fitted distribution.

## Assumptions and validity

- Each model declares a validity range (magnitude, distance, $V_{S30}$, period) as metadata. Evaluating outside the
  range is reported, not silently extrapolated.
- Natural logarithms are used throughout. Where a source paper uses $\log_{10}$, the conversion is made at the
  boundary.
- Distances are in km, $V_{S30}$ in m/s, periods in s, and accelerations in m/s^2 internally (the published models use
  $g$; conversion goes through the registry).

## Differentiation modes and non-smooth points

The median is differentiable in continuous inputs, in reverse and forward mode. Published models contain hinges
(piecewise terms in magnitude, distance saturation and $V_{S30}$ caps), where the derivative is discontinuous. Each
model's metadata will list its non-smooth points, and derivative tests will be placed on either side of them.

## Limitations

Active shallow crustal regions only; subduction and stable continental regions are not covered. The models are
empirical fits and carry the scatter of the data they were fitted to.

## References

- Abrahamson, Silva and Kamai, Earthquake Spectra 30(3), 2014, doi:10.1193/070913EQS198M
- Boore, Stewart, Seyhan and Atkinson, Earthquake Spectra 30(3), 2014, doi:10.1193/070113EQS184M
- Campbell and Bozorgnia, Earthquake Spectra 30(3), 2014, doi:10.1193/062913EQS175M
- Chiou and Youngs, Earthquake Spectra 30(3), 2014, doi:10.1193/072813EQS219M
- Idriss, Earthquake Spectra 30(3), 2014, doi:10.1193/070613EQS195M
- Baker and Jayaram, Earthquake Spectra 24(1), 2008, doi:10.1193/1.2857544
- Kaklamanos, Baise and Boore, Earthquake Spectra 27(4), 2011
