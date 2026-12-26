# Covertype

Blackard, J. (1998). Covertype. UCI Machine Learning Repository.
https://doi.org/10.24432/C50K5N • [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).

The bundled covertype.npz contains a seeded sample of 220,000 rows with
seven numeric attributes, cover type and the original zero-based row index.
To reproduce it, run prepare_covertype.py with the path to
[the original archive](https://archive.ics.uci.edu/static/public/31/covertype.zip).
Studio scales numeric features with training statistics, constructs a class 2
indicator and a partially labeled PU target, and uses elevation for regression. For the X-Learner demonstration,
Studio generates randomized treatment and a binary outcome from standardized
elevation and slope with a fixed seed. These are simulated, not observed effects.

# Criteo Uplift Prediction Dataset v2.1

Diemert, E., Betlei, A., Renaudin, C. and Amini, M.-R. (2018).
[A Large Scale Benchmark for Uplift Modeling](https://openreview.net/pdf?id=Q83-QeTB9lS).
[Source](https://huggingface.co/datasets/criteo/criteo-uplift) •
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

Not bundled. Only after explicit opt-in, Studio selects 220,000 rows from the
first 8 MiB of the pinned compressed file, shuffles deterministically, scales
the twelve features using training statistics and uses visit as outcome.
The locally adapted Criteo data retains CC BY-NC-SA 4.0. Non-commercial use only.
