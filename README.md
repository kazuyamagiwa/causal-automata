# causal-automata: GPU-Native Causal Discovery via Synchronous Cellular Automata in JAX

[![PyPI Version](https://img.shields.io/pypi/v/causal-automata.svg?cacheSeconds=3600&bust=1)](https://pypi.org/project/causal-automata/)
[![Documentation Status](https://img.shields.io/readthedocs/causal-automata/latest.svg)](https://causal-automata.readthedocs.io/en/latest/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![JAX](https://img.shields.io/badge/JAX-XLA-blue.svg)](https://github.com/jax-ml/jax)
[![Python Versions](https://img.shields.io/pypi/pyversions/causal-automata.svg?cache=1)](https://pypi.org/project/causal-automata/)

## What It Does

**causal-automata** finds cause-and-effect structure in your data. Give it a table of observations shaped `(n_samples, n_features)` and it returns a **causal DAG**: a map of which variables directly influence which, with each arrow pointing from cause to effect. It can also return the **CPDAG**, which marks the arrows the data pins down and leaves the ambiguous ones open.

It works like a small simulation. Every variable starts unconnected, and then each step does three things at once:

- **Births**: adds links that the data strongly supports.
- **Deaths**: removes links that become unnecessary once other variables are taken into account.
- **Gravity**: moves each variable up or down on an "elevation" map, so the arrows settle in the right direction.

All updates happen at the same time, so the whole run compiles into one loop that executes on a GPU or TPU through JAX.

## From Empty Grid to True Causal DAG

The animation starts with no connections at all (`A₀ = 0`). The faint grey arrows show the true causal structure, which the algorithm does not know in advance. Watch the coloured arrows as it learns:

- **Cyan**: a correct arrow it has found.
- **Amber**: a real link it first points the wrong way, then flips.
- **Dashed red**: a false link that appears and is later removed.

At each step it removes links it no longer needs and adjusts the node heights so the arrows settle. By the end, every grey arrow is covered by a matching cyan one.

**Elevation** is each variable's height, a number between 0 (low) and 1 (high), like a spot on a hillside. Every arrow is drawn downhill, from the higher node to the lower one, so a cause should sit above its effect. The animation starts with all nodes at the same height, so the arrows have no direction yet. As the steps run, the heights spread out: root causes rise to the top (red), and variables that are effects sink toward the bottom (blue). The colour bar on the right shows this mapping.

<p align="center">
  <img src="assets/elevation_convergence.gif" alt="causal-automata v0.3.6: empty grid to true DAG with ground-truth ghost reference" width="900"/>
</p>

<p align="center">
  <a href="assets/elevation_convergence.mp4">▶ MP4 (iPhone)</a>
  · regenerate with <code>python scripts/generate_hero_gif.py</code>
</p>

## 30-Second Quickstart

```bash
pip install "causal-automata[jax]"
```

```python
from causal_automata import CausalAutomaton

A = CausalAutomaton(ticks=100, k=3).fit_predict(X)  # X: (n_samples, n_features)
# Optional Markov equivalence class:
# C = CausalAutomaton(ticks=100, k=3).fit_predict(X, return_cpdag=True)
```

## Specs at a Glance

Benchmarks use [Benchpress](https://github.com/felixleopoldo/benchpress) on **NVIDIA A10** (Apptainer `--nv` where GPU is used): pcalg ER + scale-free DAGs, `p ∈ {20,50,80,100}`, `d=4`, `n=1000`, seeds `1..10` (**80 cells**), package pin `causal-automata==0.3.6`. CA grid settings: `ticks=50`, `k=3`, `alpha=0.01`. CA wall times exclude shape-matched JAX warmup (one-time XLA compile per shape).

**Scope:** CA is designed primarily for **linear continuous observational SEM**. Nonlinear SEM is out of scope and is not claimed here.

### Same-device GPU (A10)

Mean wall time and pattern F1 across the 80-cell grid (`causal_automata_vs_gcastle_gpu.json`; peers via `bpimages/gcastle:1.0.3`, `device_type: gpu`):

| Algorithm | Mean time | Mean pattern F1 | vs CA time | Role on this linear grid |
| :--- | ---: | ---: | ---: | :--- |
| **Causal Automata** | **≈0.85 s** | **≈0.75** | — | linear Gaussian SEM |
| GOLEM (GPU) | ≈354 s | ≈0.46 | ~417× | linear Gaussian SEM |
| NOTEARS-MLP (GPU) | ≈525 s | ≈0.57 | ~619× | nonlinear method (speed context) |
| MCSL (GPU) | ≈360 s | ≈0.05 | ~424× | nonlinear method (speed context) |
| GraNDAG (GPU) | ≈57 s | ≈0.09 | ~67× | nonlinear method (speed context) |

- On this **linear** grid, treat NOTEARS-MLP / GraNDAG / MCSL mainly as **GPU speed context**; low pattern F1 is expected for nonlinear methods and is not a general accuracy claim outside linear SEM.
- **GAE** was not run: the `gcastle_gae` GPU path in `bpimages/gcastle:1.0.3` hits a CUDA/CPU tensor device mismatch.

### vs linear NOTEARS (device caveat)

Against linear NOTEARS (`gcastle_notears` / SciPy L-BFGS-B; no GPU backend in that module), config `causal_automata_vs_notears.json`:

| | Device | Mean pattern F1 |
| :--- | :--- | ---: |
| Causal Automata | **GPU** | ≈0.75 |
| linear NOTEARS | **CPU** | ≈0.77 |

Mean wall time across the 80-cell grid is about **41×** lower for CA. **This is GPU CA vs CPU linear NOTEARS, not a same-device claim.** Do not read it as “41× faster than NOTEARS on GPU.”

### Broader peer set (PC / BiDAG / skeleton)

On the same graph grid, a multi-algorithm Benchpress run also reports skeleton / pattern / SHD against PC and BiDAG order-MCMC (CA pattern F1 `0.754 ± 0.121`, skeleton `0.822 ± 0.088`). See [Read the Docs — Benchmarks](https://causal-automata.readthedocs.io/en/latest/benchmarks.html) for paired wins, MCMC coverage caveats, by-family × `p` tables, and the in-repo N=100 gCastle harness.

**Reproduce:** the CA Benchpress [module](https://github.com/felixleopoldo/benchpress/tree/master/workflow/rules/structure_learning_algorithms/causal_automata) is merged upstream. Comparison configs and figures for the GPU suite and linear-NOTEARS run are in open [Benchpress PR #172](https://github.com/felixleopoldo/benchpress/pull/172) until that PR merges.

---

## Install options & low-level JAX API

```bash
pip install causal-automata
pip install "causal-automata[jax]"     # CPU JAX
pip install "causal-automata[cuda]"    # NVIDIA CUDA JAX
uv add "causal-automata[jax]"
```

High-level estimator (auto Fisher-z thresholds from `n_samples`):

```python
from causal_automata import CausalAutomaton

ca = CausalAutomaton(ticks=100, k=3, backend="jax").fit(X)  # X: (n, p)
A, E, C = ca.adjacency_, ca.elevation_, ca.cpdag_
```

Minimal JAX snippet (`ticks` / `k` are static for XLA):

```python
import jax.numpy as jnp
from causal_automata import step, run, binarize, warmup

print(warmup())  # compile on a tiny problem

N = 10
A0 = jnp.zeros((N, N))
E0 = jnp.linspace(1.0, 0.0, N)
Cov = jnp.eye(N)  # replace with empirical covariance of your data

A1, E1 = step(A0, E0, Cov, k=3)
A_final, E_final = run(A0, E0, Cov, ticks=100, k=3)
A_bin = binarize(A_final)
```

Synthetic harness & CLI:

```bash
python -m causal_automata.bayesian_synth --n 10
python -m causal_automata.bayesian_synth --n 50 --backend jax
python -m causal_automata.bayesian_synth --n 100
```

---

## How It Works: Cellular Automaton Physics

The algorithm keeps two pieces of state and updates them over a sequence of discrete **ticks**:

- **$A$**, a binary adjacency matrix. $A_{ij} = 1$ means there is an arrow $i \to j$.
- **$E \in [0,1]^N$**, an elevation for each variable (see the animation section above).

The data enters only through the empirical covariance $\mathrm{Cov}$, which is computed once and never changes.

Each tick runs four stages in this order: **gravity, V-well, death, birth**.

1. **Gravity.** First, every arrow is drawn downhill, from the higher node to the lower one, which keeps the graph free of cycles. Then each elevation drifts toward a target set by the node's neighbours: a root settles just above its children, a leaf settles just below its parents, and an isolated node keeps its height. The optional `--multihop` setting also pulls each node toward the average of its two-step neighbours, computed from $A \cdot A$. After the elevations move, arrows are redrawn downhill from the links that survived. An edge that flips mid-tick is reversed rather than deleted.
2. **V-well.** This stage changes elevations, not arrows. If two unrelated variables $i$ and $j$ both point into a shared child $k$, conditioning on $k$ makes them look related. This is called *explaining away*, and it marks $k$ as a **collider**. A collider sinks below its neighbours. Backdoor checks stop false colliders from sinking, and non-colliders are raised slightly so they cannot become false sinks.
3. **Death.** Links that are no longer needed get removed. An edge $i \text{--} j$ dies if $i$ and $j$ become unrelated once some other set of variables is taken into account. The size of that conditioning set grows over time: at tick $t$, the largest set size is $s_{\max} = \min(t+1, k)$. Early ticks only test single conditioning variables, which is a cheap exact check. Later ticks test larger sets drawn from each endpoint's neighbours.
4. **Birth.** New links appear between strongly correlated pairs that have no link yet and are not explained away by other variables. Each new arrow points downhill according to elevation.

The thresholds $\tau_{\text{death}}$ and $\tau_{\text{birth}}$ set how strong a relationship must be to keep or add a link. When you fit from samples, they are calibrated from the sample size.

NumPy (`bayesian.step`) and JAX (`jax_core.step` / `run`) share this physics. The JAX port is `@jax.jit`-compiled; `run(..., ticks=..., k=...)` marks `ticks` and `k` as **static** so `jax.lax.scan` length and `(2+k)×(2+k)` partial-corr blocks stay compile-time constants. See [JAX static arguments](https://causal-automata.readthedocs.io/en/latest/jax_static.html) for `functools.partial` patterns that avoid `ConcretizationTypeError`.

**Full documentation** (theory, physics, API, CLI): https://causal-automata.readthedocs.io/en/latest/

### Background & Origin

`causal-automata` evolved from [graphnet-automata](https://github.com/kazuyamagiwa/graphnet-automata), a sister project exploring the application of 1D cellular automata rules to dynamic network graphs. While `graphnet-automata` focuses on generalized structural evolution and terminal-based visualization, this repository specializes those concepts into a high-performance, JAX-accelerated engine specifically designed for causal discovery and DAG generation.

### Package layout

```
causal-automata/
├── causal_automata/
│   ├── __init__.py
│   ├── bayesian.py          # NumPy Bayesian CA step
│   ├── bayesian_synth.py    # Synthetic linear-DAG harness
│   ├── jax_core.py          # JAX @jit step / run
│   └── benchmark.py         # vs gCastle PC / GOLEM
├── scripts/
│   └── generate_hero_gif.py # README convergence GIF + MP4
├── assets/
│   ├── elevation_convergence.gif
│   └── elevation_convergence.mp4
├── docs/                    # Sphinx / Read the Docs
├── tests/
├── .readthedocs.yaml
├── pyproject.toml
├── README.md
└── NOTICE
```

---

## Citation

If you use `causal-automata` in research, please cite:

```bibtex
@software{yamagiwa2026causalautomata,
  author       = {Yamagiwa, Masakazu},
  title        = {causal-automata: GPU-Native Causal Discovery via Synchronous Cellular Automata in JAX},
  year         = {2026},
  version      = {0.3.6},
  url          = {https://github.com/kazuyamagiwa/causal-automata},
  license      = {Apache-2.0}
}
```

## Contributing

Issues and pull requests are welcome. Please run the synthetic / unit suite before opening a PR:

```bash
pip install -e ".[jax,dev]"
pytest -q
python -m causal_automata.bayesian_synth --n 10 --backend jax
```

## License / notice

See `NOTICE`. Copyright 2026 Masakazu Yamagiwa.
