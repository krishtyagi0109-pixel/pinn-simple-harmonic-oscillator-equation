# PINN for the Simple Harmonic Oscillator

A Physics-Informed Neural Network (PINN) that solves the simple harmonic oscillator equation

```
d²x/dt² + c·x = 0
```

using [DeepXDE](https://github.com/lululxvi/deepxde) with a PyTorch backend.

**The exact solution is never given to the model.** The network is not trained on the analytical formula or on any data. It only sees the differential equation and the initial conditions, and it derives the solution on its own.

## Background

The equation models a mass on a spring (c = k/m), a small-angle pendulum, or an LC circuit. With angular frequency ω = √c, the analytical solution is

```
x(t) = x0·cos(ωt) + (v0/ω)·sin(ωt)
```

where `x0 = x(0)` and `v0 = x'(0)`. This formula is **not used in training**. It is shown here only for reference.

## How it works

The network x_θ(t) is trained to minimize a loss made of:

1. **ODE residual:** `x'' + c·x` at random collocation points in [0, T]
2. **Initial position:** `x(0) - x0`
3. **Initial velocity:** `x'(0) - v0`

Derivatives are computed with automatic differentiation. The velocity condition uses `OperatorBC` because it constrains a derivative.

No exact solution is passed to `dde.data.PDE` (no `solution=` argument) and no error metric against it is used. The network has to find the solution by itself, using only the physics.

## Installation

```bash
pip install deepxde torch numpy scipy matplotlib
```

## Usage

Set the backend at the very top of the script, before importing DeepXDE:

```python
import os
os.environ["DDE_BACKEND"] = "pytorch"
```

Then open the notebook and run all cells. Parameters you can change:

| Parameter | Meaning | Default |
|---|---|---|
| `c` | equation constant (ω² = c) | 4 |
| `x0`, `v0` | initial position and velocity | 0, 1 |
| `T` | time window [0, T] | 6 |
| `num_domain` | collocation points | 200 |

## Validation

Because the exact solution is not used in training, the result is checked afterward using independent references:

- **Relative error** against a SciPy `solve_ivp` numerical solver
- **ODE residual** on fresh points (should be near 0)
- **Energy conservation:** E = ½v² + ½c·x² should stay constant

A low training loss alone is not enough, since x = 0 also satisfies the equation. These checks confirm the learned curve is the correct one.

## Output

<img width="1490" height="390" alt="image" src="https://github.com/user-attachments/assets/d2df38ef-53aa-4892-8ba2-27f2c8ffb6d6" />


## Limitations and notes

PINNs struggle as the time window or frequency grows. With many oscillations (for example c = 7, T = 60), a plain tanh network suffers from spectral bias and can settle on the trivial solution x = 0. Remedies:

- Hard-code the initial conditions with `apply_output_transform`
- Add Fourier features at frequency ω
- Use more collocation points
- Use time marching (solve in short windows)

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
