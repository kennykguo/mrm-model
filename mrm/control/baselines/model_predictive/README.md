# model_predictive

The prediction matrices and the quadratic program (QP) solver of the model predictive control (MPC) controllers `mpc` and `mpc_c`. The controller classes are in [mpc.py](../mpc.py); the state estimate comes from the Kalman filter in [lqg](../lqg/README.md).

## Files

| File | What it does |
| --- | --- |
| [design.py](design.py) | Builds the per-ring prediction, cost and constraint matrices, and the unconstrained equivalent gain for stability checks. |
| [box_qp.py](box_qp.py) | Solves the box-constrained quadratic program with an alternating direction method of multipliers (ADMM) iteration, batched over worlds and rings. |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`\mathbf{z}`$ | Kalman state estimate (see lqg) | mixed |
| $`\boldsymbol{\Phi}, \mathbf{G}, \mathbf{C}_\delta`$ | transition, heater input and detuning output of the augmented model | |
| $`\mathbf{U}`$ | the $`N_u`$ free heater commands, as deviations from the nominal code $`u_0`$ (not increments) | codes |
| $`U_{-1}`$ | previous applied command minus $`u_0`$ | codes |
| $`N_p, N_u`$ | prediction horizon and free moves, defaults 20 and 4 | steps |
| $`\delta_j`$ | predicted detuning error $`j`$ steps ahead | pm |
| $`q_\mathrm{pm}, r_\mathrm{codes}`$ | detuning and move scales, defaults 1 pm and 40 codes | pm, codes |
| $`s`$ | slew limit per controller step, `slew` | codes |

## design.py

`assembly_mpc_design` writes the prediction as $`\delta_j = \mathbf{F}_j \mathbf{z} + \mathbf{H}_j \mathbf{U}`$ for $`j = 1 \ldots N_p`$:

```math
\mathbf{F}_j = \mathbf{C}_\delta \boldsymbol{\Phi}^j, \qquad
H_{j,c} = \sum_{i=0}^{j-1} \mathbf{C}_\delta \boldsymbol{\Phi}^{\,j-1-i} \mathbf{G} \ \ [\min(i,\,N_u-1) = c]
```

The bracket keeps only the steps $`i`$ that use free move $`c`$. This is the move blocking: after $`N_u`$ free moves the last one is held to the end of the horizon.

The cost penalizes detuning error and the change between successive commands:

```math
J = \sum_{j=1}^{N_p} \left(\frac{\delta_j}{q_\mathrm{pm}}\right)^2 + \sum_{i=0}^{N_u-1} \left(\frac{U_i - U_{i-1}}{r_\mathrm{codes}}\right)^2
```

With $`\mathbf{D}`$ the first difference matrix (`_assembly_difference_matrix`), $`w_q = 1/q_\mathrm{pm}^2`$ and $`w_r = 1/r_\mathrm{codes}^2`$, this is $`\tfrac{1}{2} \mathbf{U}^\top \mathbf{P} \mathbf{U} + \mathbf{q}^\top \mathbf{U}`$ plus a constant, where

```math
\begin{aligned}
\mathbf{P} &= 2 \left(w_q \mathbf{H}^\top \mathbf{H} + w_r \mathbf{D}^\top \mathbf{D}\right) \\
\mathbf{q} &= \mathbf{F}_q \mathbf{z} + \mathbf{g}_\mathrm{prev}\, U_{-1}, \qquad
\mathbf{F}_q = 2 w_q \mathbf{H}^\top \mathbf{F}, \quad
\mathbf{g}_\mathrm{prev} = -2 w_r \mathbf{D}^\top \mathbf{e}_1
\end{aligned}
```

The constraints are a box on $`\mathbf{A} \mathbf{U}`$ with $`\mathbf{A} = [\mathbf{I};\ \mathbf{D}]`$. The bounds are filled each step by `LinearMPC._helper_qp_bounds` in mpc.py, with $`m`$ the `code_margin`:

```math
\begin{aligned}
u_\mathrm{min} + m - u_0 \ \le\ & U_i \ \le\ u_\mathrm{max} - m - u_0 \\
-s \ \le\ & U_i - U_{i-1} \ \le\ s \qquad (i \ge 1) \\
U_{-1} - s \ \le\ & U_0 \ \le\ U_{-1} + s
\end{aligned}
```

The design also precomputes the ADMM system inverse per ring, with $`\rho = k_\rho \cdot \mathrm{mean}(\mathrm{diag}\, \mathbf{P})`$ ($`k_\rho`$ is `rho_scale`, default 0.1) and $`\sigma = 10^{-9}`$:

```math
\mathbf{M}^{-1} = \left(\mathbf{P} + \sigma \mathbf{I} + \rho\, \mathbf{A}^\top \mathbf{A}\right)^{-1}
```

| Function | What it computes |
| --- | --- |
| `helper_mpc_equivalent_gain` | the unconstrained law $`U_0 = -\mathbf{k}_z \mathbf{z} - k_p U_{-1}`$, with $`\mathbf{k}_z`$ and $`k_p`$ the first rows of $`\mathbf{P}^{-1} \mathbf{F}_q`$ and $`\mathbf{P}^{-1} \mathbf{g}_\mathrm{prev}`$ |
| `physics_mpc_closed_loop_spectral_radius` | largest eigenvalue magnitude of that law plus the Kalman filter in closed loop with another linear plant; below 1 is stable |

## box_qp.py

`solver_admm_box_qp` solves $`\min\ \tfrac{1}{2} \mathbf{x}^\top \mathbf{P} \mathbf{x} + \mathbf{q}^\top \mathbf{x}`$ subject to $`\mathbf{l} \le \mathbf{A} \mathbf{x} \le \mathbf{h}`$. Here $`\mathbf{x}`$ is the decision vector, $`\mathbf{z}`$ is the copy of $`\mathbf{A}\mathbf{x}`$ kept inside the box (not the Kalman state) and $`\mathbf{y}`$ is the dual. One iteration, with relaxation $`\alpha`$ (default 1.6):

```math
\begin{aligned}
\tilde{\mathbf{x}} &= \mathbf{M}^{-1} \left(\sigma \mathbf{x} - \mathbf{q} + \mathbf{A}^\top (\rho \mathbf{z} - \mathbf{y})\right) \\
\mathbf{x}^+ &= \alpha \tilde{\mathbf{x}} + (1 - \alpha)\, \mathbf{x} \\
\hat{\mathbf{z}} &= \alpha \mathbf{A} \tilde{\mathbf{x}} + (1 - \alpha)\, \mathbf{z} \\
\mathbf{z}^+ &= \mathrm{clip}\left(\hat{\mathbf{z}} + \mathbf{y} / \rho,\ \mathbf{l},\ \mathbf{h}\right) \\
\mathbf{y}^+ &= \mathbf{y} + \rho\, (\hat{\mathbf{z}} - \mathbf{z}^+)
\end{aligned}
```

Each problem in the batch stops on its own when both residuals are below `tol`:

```math
\max \lvert \mathbf{A} \mathbf{x}^+ - \mathbf{z}^+ \rvert < \mathrm{tol}, \qquad
\max \lvert \rho\, \mathbf{A}^\top (\mathbf{z}^+ - \mathbf{z}) \rvert < \mathrm{tol}
```

Without a warm start, $`\mathbf{z}`$ begins at $`\mathrm{clip}(\mathbf{A}\mathbf{x}_0, \mathbf{l}, \mathbf{h})`$ and $`\mathbf{y}`$ at zero. Hitting `max_iter` returns the current approximate solution together with the iteration count and both residuals.
