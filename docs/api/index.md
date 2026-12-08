# API reference

The pages below render the docstrings of the modules that exist today. Packages for later phases are listed at the
end as planned; they hold no public API yet.

## Core interfaces and units

```{eval-rst}
.. automodule:: eqhazard.core.interfaces
   :exclude-members: PyTree, Params

.. automodule:: eqhazard.core.units
```

## Motions and provenance

```{eval-rst}
.. automodule:: eqhazard.motion.provenance
```

## Registry

```{eval-rst}
.. automodule:: eqhazard.registry
```

## Reference values

```{eval-rst}
.. automodule:: eqhazard.testing.provenance
```

## Test support

```{eval-rst}
.. automodule:: eqhazard.testing.tolerances

.. automodule:: eqhazard.testing.motions

.. automodule:: eqhazard.testing.fixtures

.. automodule:: eqhazard.testing.invariants

.. automodule:: eqhazard.testing.strategies

.. automodule:: eqhazard.testing.jaxprs
```

## Configuration

```{eval-rst}
.. automodule:: eqhazard.config
```

## Planned packages

These packages exist as empty placeholders and carry no API yet.

| Package | Content | Phase |
| --- | --- | --- |
| `eqhazard.io` | Readers (PEER AT2, COSMOS, text, miniSEED, HDF5) | 01 |
| `eqhazard.motion` | Processing transforms (provenance is implemented) | 01 |
| `eqhazard.im` | Intensity measures | 02 |
| `eqhazard.gmm` | Ground-motion models and correlation | 03 |
| `eqhazard.source` | Sources and magnitude-frequency distributions | 04 |
| `eqhazard.psha` | Hazard calculation | 05 |
| `eqhazard.target` | Target spectra | 06 |
| `eqhazard.select` | Record selection | 07 |
| `eqhazard.stochastic` | Stochastic simulation | 08 |
| `eqhazard.uq` | Uncertainty and sensitivity | 09 |
| `eqhazard.physics`, `eqhazard.contracts` | Physics-based generators and their contracts | 10 |
| `eqhazard.benchmarks` | Benchmark suite | 11 |
