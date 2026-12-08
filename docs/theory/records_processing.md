# Records and processing

```{admonition} Status
:class: warning
Implemented: the `Provenance` tags and their combination rule (`eqhazard.motion.provenance`) and the `Motion` data
class. Planned, arriving in Phase 01 and not implemented yet: readers, baseline correction, resampling, rotation,
windowing and filters.
```

## Provenance (implemented)

Every motion carries one of five tags, ordered from measured to most synthetic:

$$
\mathrm{MEASURED} < \mathrm{SCALED\_MEASURED} < \mathrm{SPECTRALLY\_MATCHED} < \mathrm{SYNTHETIC\_PHYSICS} < \mathrm{SYNTHETIC\_STOCHASTIC}.
$$

A quantity derived from inputs with tags $p_1,\dots,p_k$ receives $\operatorname{combine}(p_1,\dots,p_k) = \max_i p_i$
on this scale. The operation is idempotent, commutative and associative, and it never returns a tag less synthetic than
any input, so a transform cannot turn a synthetic motion into a measured one. Amplitude scaling maps `MEASURED` to
`SCALED_MEASURED` and leaves every other tag unchanged. A suite reports a count per tag; it is never collapsed to one
label. The executed example is in {doc}`../book/getting_started/01_motions_and_provenance`.

The tag records the least-measured link of the chain, not the chain itself. The `source` and `config_hash` fields
carry the rest.

## Processing (planned, Phase 01)

For a sampled acceleration $a_k = a(k\,\Delta t)$, $k = 0,\dots,n-1$, the phase will implement the following.

- **Baseline correction.** Subtract a least-squares polynomial of stated order from the record. The order is an input,
  and the choice affects velocity and displacement more than acceleration.
- **Rotation of a horizontal pair.** The component at azimuth $\theta$ is
  $a_\theta = a_1\cos\theta + a_2\sin\theta$. Rotation is linear and preserves the energy of the pair,
  $a_\theta^2 + a_{\theta+\pi/2}^2 = a_1^2 + a_2^2$.
- **Resampling.** Band-limited (Fourier) resampling for records that are periodic or tapered to zero, and linear
  interpolation otherwise, with the choice recorded.
- **Windowing and tapering.** A taper $w_k\in[0,1]$ applied before filtering; the valid-sample count `n_valid` marks
  padding in fixed-capacity batches.
- **Filtering.** A Butterworth low-pass filter of order $m$ and corner $f_c$ has squared magnitude
  $|H(f)|^2 = 1/(1+(f/f_c)^{2m})$. Applying it forward and backward gives zero phase and an amplitude response equal
  to that squared magnitude, so the effective roll-off is steeper than a single pass.

## Assumptions and validity

- Records are uniformly sampled and single- or multi-component; the time axis is the last axis.
- Acceleration is held in m/s^2. Conversion from other units passes through the reference registry whenever it needs
  standard gravity.
- Filtering and baseline correction are valid only within the bandwidth the record supports. Corner frequencies must be
  chosen from the record and are never defaulted silently.

## Differentiation and non-smooth points

Rotation, scaling, tapering and filtering are linear in the record and differentiable in it. The rotation angle enters
smoothly. Provenance tags are static metadata and never enter a traced computation. Order selection (polynomial order,
filter order) is discrete and not differentiable.

## Limitations

Processing choices change long-period content. A processed record is a different quantity from the raw record, and the
library will keep both the processing parameters and the source in the motion's metadata.

## References

- Boore and Bommer, Soil Dyn. Earthquake Eng. 25(2), 2005.
- Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., SIAM, 2002 (round-off bounds used for tolerances).
