# fvcon

A forecasting library with Conditional Output based models.

Conditional Output (CO) is a simple, non-linear and non-parametric prediction model,
that predicts a label (numerical or categorical) on the basis of the classes of its features.
CO calculates the typical value (mean, median or mode) of the label for each class combination of all its features.
If the features are not categorical, they are quantized.

A Conditional Output Network (CON) is a network based on Conditional Output, where each node performs a label prediction
based on at most h inputs.

A Space Conditional Output Network (SCON) is a Conditional Output Network that takes into consideration only the
space dimension: a SCON predicts a label based on one or more features, where both the label and the features are
considered at the same time step (T0).

A Time Conditional Output Network (TCON) is a Conditional Output Network that takes into consideration only the
time dimension: a TCON forecasts a label based only on its present and past, without considering other features.

A Space Time Conditional Output Network (STCON) is a Conditional Output Network that takes into consideration both
space and time dimension: a STCON forecasts the future value of a label based on the present and on the past of
many features (which can include the label itself).

This library presents several models of SCONs, TCONs and STCONs.

Check the graphs in the
[docs folder](https://github.com/fventrella/fvcon/tree/main/docs)
of the GitHub repository, to discover the architecture of the various models.

Paper:
[Conditional Output Networks](https://doi.org/10.5281/zenodo.24942373)


---

## Installation

```bash
pip install fvcon
```

Requires Python 3.10 or newer.  Dependencies are installed automatically.

To install from source, for local development:

```bash
git clone https://github.com/fventrella/fvcon.git
cd fvcon
pip install -e .
```

---

## Quick start

Complete, runnable examples are in the
[examples folder](https://github.com/fventrella/fvcon/tree/main/examples)
of the GitHub repository.

To run them, clone the repository (or download the folder) after installing the package:

```bash
pip install fvcon
git clone https://github.com/fventrella/fvcon.git
cd fvcon/examples
```

---

## Citation

If you use `fvcon` in your research, please cite:

```bibtex
@misc{ventrella_2026_24942373,
  author       = {Ventrella, Francesco},
  title        = {Conditional Output Networks},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {1.0.0},
  doi          = {10.5281/zenodo.24942373},
  url          = {https://doi.org/10.5281/zenodo.24942373},
}
```

---

## License

Released under the MIT License. See the [LICENSE](https://github.com/fventrella/fvcon/blob/main/LICENSE) file.

## Author

Francesco Ventrella, fventrella.research@gmail.com, https://orcid.org/0009-0009-6034-6680