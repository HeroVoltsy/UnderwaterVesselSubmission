# From Stochastic Acoustic Modeling to Surrogate-Guided Machine Learning

**A Cross-Site Framework for Underwater Acoustic Analysis**

## Overview

This repository contains the research manuscript, figures, experimental outputs, and supporting materials for a computational investigation of underwater acoustic data across multiple monitoring sites.

The study combines exploratory data analysis, stochastic modeling, temporal diagnostics, unsupervised acoustic regime discovery, and surrogate-guided machine learning to investigate acoustic variability and predictive performance under cross-site distribution shifts.

The research focuses on the computational characterization of underwater acoustic measurements rather than claiming verified vessel detection or physically calibrated vessel-energy estimation.

## Research Objectives

- Characterize spectral and temporal acoustic patterns across monitoring sites.
- Investigate cross-site heterogeneity and temporal dependence.
- Evaluate stochastic approaches for modeling acoustic variation.
- Explore unsupervised acoustic regime discovery and surrogate modeling.
- Develop spectral and temporal representations for machine learning.
- Evaluate predictive performance using Leave-One-Site-Out (LOSO) validation.
- Compare stochastic and machine learning prediction pipelines.

## Methodological Framework

The investigation follows an integrated computational workflow:

1. **ETL and Data Integrity** — Dataset inspection, schema validation, timestamp checks, and recording-quality assessment.
2. **Exploratory Data Analysis** — Spectral distributions, frequency correlations, site-level profiles, and temporal coverage.
3. **Temporal Diagnostics** — Autocorrelation, recording gaps, transition distributions, and stationarity analysis.
4. **Dimensionality Reduction** — Principal Component Analysis (PCA) for examining acoustic representation structure.
5. **Stochastic Modeling** — Gaussian, robust Gaussian, Gaussian mixture, and compound-Poisson jump-diffusion approaches.
6. **Unsupervised Learning** — Acoustic regime discovery using density-based clustering.
7. **Surrogate Modeling** — CatBoost-based approximation of unsupervised acoustic regime labels.
8. **Feature Engineering** — A 52-feature representation combining spectral and temporal information.
9. **Machine Learning Benchmarking** — Ridge, ExtraTrees, XGBoost, LightGBM, CatBoost, Voting, and Stacking.
10. **Cross-Site Validation** — Seven-fold Leave-One-Site-Out evaluation.
11. **Final Prediction** — Held-out test prediction generation and competition benchmarking.

## Experimental Highlights

| Experiment | Result |
|---|---:|
| Monitoring sites | 10 |
| Acoustic observations | 1,715,779 |
| Common frequency bands in consolidated schema | 62 |
| Selected acoustic representation | 25 frequency bands |
| Pooled PCA variance explained by first 3 components | 95.26% |
| Best stochastic model by mean LOSO NLL | Compound-Poisson jump diffusion |
| Best ML model by macro LOSO PR-AUC | ExtraTrees |
| Initial stochastic public leaderboard score | 0.617241087 |
| Final prediction pipeline public leaderboard score | 0.692707908 |

The public leaderboard scores are competition metrics and should not be interpreted as LOSO validation metrics or calibrated estimates of vessel-generated acoustic energy.

## Repository Structure

```text
latex/
├── main.tex
├── references.bib
├── README.md
├── figures/
│   ├── Spectral analysis
│   ├── Temporal diagnostics
│   ├── PCA visualizations
│   └── LOSO benchmark plots
├── results/
│   ├── Experimental CSV outputs
│   ├── Validation metrics
│   └── Supporting JSON files
├── main.pdf
├── main.aux
├── main.bbl
├── main.blg
├── main.fdb_latexmk
├── main.fls
└── main.log
```

*The generated LaTeX auxiliary files and PDF are build artifacts and may not be present in a clean checkout.*

## Requirements

The manuscript can be compiled locally using:

- Ubuntu or another Linux distribution
- TeX Live
- `latexmk`
- BibTeX
- `natbib`
- `graphicx`
- `subcaption`
- `booktabs`
- `float`

Install the required LaTeX packages on Ubuntu:

```bash
sudo apt update

sudo apt install -y \
    latexmk \
    texlive-latex-base \
    texlive-latex-recommended \
    texlive-latex-extra \
    texlive-bibtex-extra \
    texlive-fonts-recommended \
    texlive-publishers
```

## Compiling the Manuscript

Navigate to the manuscript directory:

```bash
cd ~/Projects/UnderwaterVesselProject/latex
```

Compile:

```bash
latexmk -pdf -bibtex \
    -interaction=nonstopmode \
    -file-line-error main.tex
```

The generated manuscript will be available as:

```text
main.pdf
```

Open it using:

```bash
xdg-open main.pdf
```

To clean auxiliary build files:

```bash
latexmk -C
```

Then rebuild using the compilation command above.

## Bibliography

References are maintained in `references.bib` and processed through BibTeX using the `plainnat` bibliography style.

The manuscript uses parenthetical author-year citations through `natbib`:

```latex
\usepackage[round,authoryear]{natbib}
```

Example:

```latex
\citep{hastie2009}
```

## Scientific Scope and Limitations

The following distinctions are important when interpreting the findings:

- Acoustic regime labels are not verified vessel labels.
- CatBoost surrogate predictions approximate the unsupervised target and are not calibrated vessel probabilities.
- The selected frequency-band measurements are not assumed to be physically calibrated sound-pressure levels.
- Competition leaderboard performance is distinct from cross-site validation performance.
- Direct estimation of vessel-generated acoustic energy requires appropriate calibration and independent reference measurements.
- The analysis is computational and domain-agnostic; ecological and physical interpretations require assessment by domain specialists.

## Reproducibility

The repository preserves the manuscript, bibliography, visualizations, and selected experimental outputs.

For full reproducibility, future releases should also include:

- Data provenance and acquisition documentation.
- Preprocessing configurations.
- Feature definitions.
- Model hyperparameters.
- Validation fold manifests.
- Experiment tracking records.
- Prediction-generation scripts.
- Software and dependency versions.

Original datasets may be subject to their respective access and redistribution restrictions.

## Research Positioning

This work approaches underwater acoustic analysis from a computational perspective, emphasizing statistical characterization, temporal structure, cross-site validation, and predictive modeling.

It aims to contribute a reproducible analytical framework for studying heterogeneous underwater acoustic observations while maintaining appropriate distinctions between computational predictions and verified physical phenomena.

## License

No license is currently specified. Dataset rights, source-code licensing, and manuscript reuse permissions should be established before public redistribution.

## Citation

If referencing this work, cite the manuscript using its final published or preprint bibliographic information once available.

**Status:** Research manuscript under development.
