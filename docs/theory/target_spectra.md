# Target spectra

```{admonition} Status
:class: warning
Planned: arrives in Phase 06. Nothing on this page is implemented yet. It states the equations the phase will
implement.
```

## Conditional mean spectrum

Let $T^*$ be the conditioning period and $\varepsilon(T^*) = \big(\ln Sa(T^*) - \mu_{\ln Sa}(T^*)\big)/\sigma_{\ln Sa}(T^*)$
the standardized residual at the conditioning level, taken from the ground-motion model for a scenario with magnitude
$M$ and distance $R$. The conditional mean of the log spectral acceleration at another period $T_i$ is (Baker 2011)

$$
\mu_{\ln Sa(T_i)\mid\ln Sa(T^*)} = \mu_{\ln Sa}(M,R;T_i) + \rho(T_i,T^*)\,\varepsilon(T^*)\,\sigma_{\ln Sa}(T_i),
$$

with $\rho$ the correlation of the spectral residuals (Baker and Jayaram 2008). The conditional standard deviation is

$$
\sigma_{\ln Sa(T_i)\mid\ln Sa(T^*)} = \sigma_{\ln Sa}(T_i)\sqrt{1-\rho(T_i,T^*)^2}.
$$

At $T_i = T^*$ the conditional mean equals the conditioning level and the conditional standard deviation is zero.

## Conditional spectrum with variability

For a vector of periods the log spectrum is multivariate normal. Partition it into the conditioning ordinate (index 2)
and the remaining ordinates (index 1). The conditional distribution of the remaining ordinates is normal with

$$
\mu_{1\mid 2} = \mu_1 + \Sigma_{12}\Sigma_{22}^{-1}(x_2-\mu_2),\qquad
\Sigma_{1\mid 2} = \Sigma_{11} - \Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21},
$$

with $\Sigma_{ij} = \rho(T_i,T_j)\,\sigma_i\sigma_j$. Sampling target spectra from this distribution is the input to
record selection ({doc}`selection`).

## Exact conditional spectrum

The scenario-based spectrum above uses one magnitude, distance and $\varepsilon$. The exact conditional spectrum
instead weights the scenario spectra by the deaggregation weights of the hazard at the conditioning level
({doc}`psha`), so the target reflects the full set of contributing events. The planned implementation computes the
mixture of the scenario distributions with those weights.

## Code design spectra

Code design spectra (for example ASCE/SEI 7-22, Chapter 11) are defined by the standard's own procedure and tables.
That document is paywalled and its tables are not reproduced; the implementation will take them from a verified
registry entry or will not be provided.

## Assumptions and validity

- The ground-motion model and the correlation model are the ones used for the hazard. Their validity ranges bound the
  periods and scenarios.
- Residuals are jointly normal in log space. $\Sigma_{22}$ must be invertible, and the conditioning on a single period
  keeps this trivially true.

## Differentiation modes and non-smooth points

The conditional mean and covariance are smooth in $\mu$, $\sigma$, $\rho$ and $\varepsilon$, in both modes. The
square root in the conditional standard deviation has an infinite derivative at $|\rho|=1$ (the conditioning period
itself), which the implementation must treat as a special case.

## Limitations

The conditional mean spectrum describes the mean target only. It has no variability, so matching it alone understates
the spread of spectral shapes in a suite.

## References

- Baker, J. Struct. Eng. 137(3), 2011, doi:10.1061/(ASCE)ST.1943-541X.0000215
- Baker and Jayaram, Earthquake Spectra 24(1), 2008, doi:10.1193/1.2857544
- Lin, Wang and Baker, Earthquake Spectra 29(1), 2013.
- ASCE/SEI 7-22, Chapter 11 (paywalled).
