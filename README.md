# Spectral Lab
An independent English-language course project on [Rahaman et al., ICML 2019](https://proceedings.mlr.press/v97/rahaman19a.html).

[Open the interactive study](https://anti-mozhang.github.io/spectral-bias-lab/)

Open index.html locally. No server or dependencies are needed for the replay. The SVG drawings and silent film use our own training records.

To regenerate runs.js use Python 3.12 and NumPy 2.5.5. Set OPENBLAS_NUM_THREADS=1 and run python train.py. Numerical differences can accumulate across platforms. Each record stores seed, boost (target amplitude at k=16), y (128 samples), and f (step, MSE, normalized amplitudes at 2/4/8/16, predictions). Each run includes initialization. The project adapts the first experiment at reduced scale. See the page for scope and limitations.
