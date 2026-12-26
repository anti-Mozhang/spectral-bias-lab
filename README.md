# Spectral Lab

[Explore the interactive study](https://anti-mozhang.github.io/spectral-bias-lab/) · [Original paper](https://proceedings.mlr.press/v97/rahaman19a.html) · [Supplement A.1](https://proceedings.mlr.press/v97/rahaman19a/rahaman19a-supp.pdf) · [Authors’ notebook](https://github.com/nasimrahaman/SpectralBias/blob/master/ICML_SpectralBias.ipynb)

An independent, AI-assisted course reproduction of **Experiment 1** in Rahaman et al., ICML 2019, plus a smaller controlled pilot. This site is unaffiliated with the authors. Open index.html in a modern browser, online or offline. The site needs no server, build system or external libraries.

## Verify without retraining

From the directory containing index.html use Python and NumPy (tested with 1.26.3).

    python check.py
    python summarize.py

The checker reconstructs all targets from seeds, checks paired initialization, compares direct sine/cosine projections to FFT results, checks residual energy and audits the pilot. The second command regenerates study.js and timings.csv. Use a separate output directory with --out to preserve shipped files (create it first).

* records/pair-101.npz through pair-110.npz contain predictions [2,801,200], approximate layer norms [2,801,6], steps, phases (radians), frequencies and seed. Axis 0 selects equal then rising amplitudes. No trained checkpoints are required for replay.
* study.js contains mean amplitude ratios, fractions within 20% complex error, loss means and sample SDs, mean norms, event counts and an illustrative signal pair (seed 101) for each of 801 checkpoints. Display values are rounded after analysis.
* timings.csv gives one row per condition, seed and frequency. The first_80 and first_5_within_20 columns use -1 for no observed crossing. The latter records the start of five consecutive complex-error hits. The web table computes the first crossing of the **mean** ratio, distinct from averaging per-seed crossing times.
* runs.js contains six pilot runs. Each frame holds step, MSE, magnitude ratios for 2/4/8/16 and 128 predictions. Pilot display values use the stored precision.

## Retrain in a separate directory

Use PyTorch 2.2.2+cu121 and NumPy 1.26.3 on a CUDA GPU (tested on RTX 3060 Laptop, float32). Run these from the web directory.

    python experiment.py --out rerun
    python check.py --data rerun
    python summarize.py --data rerun --out rerun

For a smoke test use python experiment.py --out smoke --pairs 1 --steps 1000. The full audit expects all ten pairs and all 80,000 steps. The pilot uses python train.py (Python 3.12, NumPy 2.5.5, OPENBLAS_NUM_THREADS=1); this replaces runs.js. Numerical results can vary across platforms.

The GPU code batches independent networks, uses summed per-network MSE, fused Adam and CUDA graphs. Initial weights are the defaults from five 256-wide hidden layers plus a linear output. Ten random phase vectors use seeds 101–110, paired across conditions. We use the appendix schedule (ten runs of 80k steps per condition) and the notebook learning rate (0.0003) and half-open grid. Unlike direct iteration on W, norm estimates use ten power iterations on WᵀW. Neither norm estimates nor conditional first-hit times establish a causal or universal learning order.

## Media

training.mp4 shows the two conditions and seed 101, sampled every 500 steps. replay.mp4 shows the smaller pilot, sampled every 50 steps. Both are silent. The SVG paths, signal decomposition, heatmaps and charts are generated in lab.js and compare.js from the included experimental data.
