# PINN for the Simple Harmonic Oscillator

A Physics-Informed Neural Network (PINN) that solves the simple harmonic oscillator equation

```
d²x/dt² + c·x = 0
```

using [DeepXDE](https://github.com/lululxvi/deepxde) with a PyTorch backend. The network learns from the ODE itself and the initial conditions, with no training data.

## Background

The equation models a mass on a spring (c = k/m), a small-angle pendulum, or an LC circuit. With angular frequency ω = √c, the exact solution is

```
x(t) = x0·cos(ωt) + (v0/ω)·sin(ωt)
```

where `x0 = x(0)` and `v0 = x'(0)`.

## How it works

The network x_θ(t) is trained to minimize a loss made of:

1. **ODE residual:** `x'' + c·x` at random collocation points in [0, T]
2. **Initial position:** `x(0) - x0`
3. **Initial velocity:** `x'(0) - v0`

Derivatives are computed with automatic differentiation. The velocity condition uses `OperatorBC` because it constrains a derivative.

## Installation

```bash
pip install deepxde torch numpy scipy matplotlib
```

## Usage

```bash
export DDE_BACKEND=pytorch   # or set it at the top of the script, before importing deepxde
jupyter notebook
```

Open the notebook and run all cells. Parameters you can change:

| Parameter | Meaning | Default |
|---|---|---|
| `c` | equation constant (ω² = c) | 4 |
| `x0`, `v0` | initial position and velocity | 0, 1 |
| `T` | time window [0, T] | 6 |
| `num_domain` | collocation points | 200 |

## Validation

Since PINNs can look converged while being wrong, the result is checked three ways:

- **Relative error** against a SciPy `solve_ivp` reference
- **ODE residual** on fresh points (should be near 0)
- **Energy conservation:** E = ½v² + ½c·x² should stay constant

## Results

| Setup | Oscillations | Outcome |
|---|---|---|
| c = 4, T = 6 | about 2 | matches the reference solver |
| c = 7, T = 60 | about 25 | fails with the plain network (see below) |

## Limitations and notes

PINNs struggle as the time window or frequency grows. With many oscillations, a plain tanh network suffers from spectral bias and can settle on the trivial solution x = 0. Remedies:

- Hard-code the initial conditions with `apply_output_transform`
- Add Fourier features at frequency ω
- Use more collocation points
- Use time marching (solve in short windows)

## Output
  <img width="1490" height="390" alt="image" src="https://github.com/user-attachments/assets/52fe0af3-7607-49c6-8892-97f69b5d3c96" />


## Project structure

```
.
├── oscillator_pinn.ipynb   # training, evaluation, plots
└── README.md
```

## Dependencies

- Python 3.10+
- DeepXDE
- PyTorch
- NumPy, SciPy, Matplotlib

## License

MIT
