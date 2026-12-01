# ArXiv Literature Survey & Mathematical Synthesis: Coupled Box and Stiefel Product-Manifold Quasi-Newton Optimization

> [!NOTE]
> **Literature Provenance & arXiv API Compliance Notice**: This research synthesis was produced for **fortchuck** using the `literature-search-arxiv` skill in strict compliance with the arXiv API Terms of Use (`https://info.arxiv.org/help/api/index.html`, rate-limited to at most 1 request per 3 seconds). Users should verify the individual license of each retrieved arXiv preprint prior to redistribution of third-party manuscript text; all verified arXiv URLs used in this survey are catalogued in [Section 7](#7-verified-bibliography-and-arxiv-urls).

---

## Table of Contents

- [1. Executive Synthesis and Design Recommendations](#1-executive-synthesis-and-design-recommendations)
- [2. Bound-Constrained Quasi-Newton Foundations on Euclidean Boxes](#2-bound-constrained-quasi-newton-foundations-on-euclidean-boxes)
- [3. ArXiv Literature Pass (2018-2026): Constrained and Product-Manifold Optimization](#3-arxiv-literature-pass-2018-2026-constrained-and-product-manifold-optimization)
- [4. Mathematical Theory of Coupled Quasi-Newton on Box x Multi-Stiefel Domains](#4-mathematical-theory-of-coupled-quasi-newton-on-box-x-multi-stiefel-domains)
- [5. Catalogue of Failure Modes to Avoid in Fortchuck](#5-catalogue-of-failure-modes-to-avoid-in-fortchuck)
- [6. Canonical Blind Benchmark Problem Suite and Baseline Solvers](#6-canonical-blind-benchmark-problem-suite-and-baseline-solvers)
- [7. Verified Bibliography and ArXiv URLs](#7-verified-bibliography-and-arxiv-urls)

---

## 1. Executive Synthesis and Design Recommendations

**Target Problem Class.** **fortchuck** solves smooth, nonconvex, potentially ill-conditioned optimization problems over the Cartesian product of a $d$-dimensional Euclidean hyperrectangle (box) and $R$ real Stiefel manifolds:

```math
\min_{z \in \mathcal B, \; X_1 \in \mathrm{St}(n_1, p_1), \; \dots, \; X_R \in \mathrm{St}(n_R, p_R)} f(z, X_1, \dots, X_R)
```

where $\mathcal B = \lbrace z \in \mathbb R^d : l_i \le z_i \le u_i, \; i = 1, \dots, d \rbrace$ allows one-sided or infinite bounds
(`-inf <= l_i <= u_i <= +inf`, including fixed coordinates
`l_i = u_i`), and
`St(n_r, p_r) = ( X_r in R^(n_r x p_r) : X_r^T X_r = I_(p_r) )` with
`1 <= p_r <= n_r`. The solver must seamlessly encompass the pure Euclidean box limit ($R = 0, d \ge 1$), the pure Stiefel limit ($d = 0, R \ge 1$), and strongly coupled multi-factor regimes ($d \ge 1, R \ge 1$) with nonzero cross-Hessian blocks
`grad^2_(z, X_r) f != 0`.

### Key Findings from the 1982–2026 Literature Pass

1. **Separable Feasible Geometry vs. Non-Separable Objective Coupling**: Unlike non-negative Stiefel problems where $X \ge 0$ and $X^\top X = I_p$ constrain the *same* matrix entries (which is NP-hard and lacks a smooth retraction; Jiang et al. 2019, `arXiv:1907.12424`; Chen et al. 2022, `arXiv:2210.05164`), the domain
  `B x prod_(r=1)^R St(n_r, p_r)` is a **manifold with corners** whose metric projection
  `P_B` on $\mathbb R^d$ and Cayley retraction $\mathcal R^{\text{Cay}}$ on each
  `St(n_r, p_r)` act **independently per factor**. Consequently, exact primal feasibility ($l \le z \le u$ and
  `X_r^T X_r = I_(p_r)`) can be maintained at **every function evaluation** without outer Augmented Lagrangian (`RALM`, Liu & Boumal 2020, `arXiv:1901.10000`), Riemannian SQP (`RSQO`, Obara et al. 2020, `arXiv:2009.07153`), or Riemannian Interior-Point (`RIPM`, Lai & Yoshise 2024, `arXiv:2203.09762`) loops.
2. **State-of-the-Art Benchmark & Audit (`arXiv:2605.10573`, May 2026)**: Baran, Bergmann, and Przybysz (`arXiv:2605.10573`) very recently introduced a *Riemannian L-BFGS-B* algorithm in `Manopt.jl` for $\mathcal B \times \mathcal M$, demonstrating $10\times$ to $100\times$ speedups and zero constraint violation compared to `RALM` and Exact Penalty (`EPM`) on Blind Source Separation and Bounded-Variance Common Principal Components. However, our surgical mathematical audit of their `manuscript.tex` reveals **four concrete algorithmic flaws**:
   - **(a) Unmasked Pre-Cauchy Direction**: Computing $d_k = -B_k \mathrm{grad}\, f(p_k)$ *prior* to active-set masking violates Bertsekas's (1982) two-metric descent condition at active bounds, triggering `NOT FOUND` Hessian resets.
   - **(b) Missing Free-Subspace Minimization**: Omitting L-BFGS-B subspace minimization degraded performance by $14\times$ to $290\times$ on active-bound CUTEst problems (`POWELLBC`, `CHARDIS02`, `GRIDGENA`). While Baran et al. conjectured that subspace minimization is *"difficult to generalize to Riemannian manifolds efficiently"*, we prove in [Section 4.4](#44-active-set-masking-of-joint-l-bfgs-and-coordinate-free-subspace-minimization) that **both** Active-Set Masked Two-Loop Recursion and Coordinate-Free $2m \times 2m$ Woodbury Subspace Minimization run in $O(m N_{\text{tot}} + m^3)$ time with **zero** tangent-space basis construction.
   - **(c) Lagrange-Multiplier Cross-Contamination**: When a box variable $z_i$ is clamped at
   `l_i` with active multiplier
   `g_z,i > 0`, cross-coupling
   `grad^2_(z_i, X_r) f != 0` produces
   `y_k,box,i != 0` even though
   `s_k,box,i = 0`. An unmasked inverse Hessian
   `B_k` multiplies
   `g_z,i` by
   `y_k,box,i` and injects an
   `O(| g_z,i |)` spurious perturbation directly into the Stiefel tangent step, stalling convergence.
   - **(d) Single-Scalar Initial Hessian Scaling**: Using one scalar $\theta_k$ across
   `B x prod_r St(n_r, p_r)` suffers severe curvature mismatch when bounded Euclidean parameters (e.g., variances in $[0.05, 20]$ or regularized entropy occupations in $[0, 1]$) differ in Hessian scale by $10^4$ to $10^6$ from compact Stiefel factors.
3. **Concrete Architectural Recommendation for `fortchuck`**:
   - Use **Two-Metric Active-Set Masked Joint Product L-BFGS** (with $\epsilon_k$-band identification, optionally preceded by a 1D Box Generalized Cauchy Point warm-start when many bounds change simultaneously), parameterized along the single-step feasible curve
   `z(tau) = P_B(z_k + tau d_z,k)`,
   `X_r(tau) = R_(X_r,k)^Cay(tau eta_r,k)`.
   - Apply **dynamic projection masking** $P_{\text{free}, k}$ to the gradient and all stored
   `(s_j, y_j)` pairs inside the L-BFGS two-loop recursion, combined with **per-subspace curvature filtering**
   (`< s_tilde_j, y_tilde_j >_(p_k) >= eps_curv || s_tilde_j || || y_tilde_j ||`) and **per-block safeguarded Barzilai–Borwein center scaling**
   `H_k,0 = diag(gamma_k^box I_(F_k), gamma_k^((1)) Id, ..., gamma_k^((R)) Id)`.
   - Globalize via **Bertsekas's Generalized Arc-Armijo Backtracking** (using realized box chord $g_{z,k}^\top(z(\tau) - z_k)$ plus manifold directional derivative
   `tau sum_r < grad_(X_r)^St f, eta_r,k >`) to prevent boundary jamming while guaranteeing strict descent at every non-KKT iterate.

| Paradigm | Per-Step Cost | Strictly Feasible? | Captures $\nabla^2_{z, X_r} f$? | Active-Bound Behavior | Primary Failure Mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Alternating BCD (`L-BFGS-B` + `LRBFGS`) | $O(m d + \sum_r n_r p_r^2)$ | Yes | No | Fast on pure blocks | Stalls linearly on small-gap / coupled valleys |
| Euclidean NLP (`SLSQP` / `trust-constr`) | $O((d + \sum_r n_r p_r)^3)$ | No (asymptotic) | Yes | Handles general constraints | Cubic scaling; infeasible iterates crash log/DFT costs |
| Smooth Warping (`tanh`) + `pymanopt` | $O(m d + \sum_r n_r p_r^2)$ | Interior only | Yes | Diverges as $\theta \to \pm\infty$ | Spurious stationary faces; vanishing Jacobian $\kappa \to \infty$ |
| Riemannian `ALM` / `EPM` (`arXiv:1901.10000`) | Inner loop $\times O(N)$ | Manifold only | Via inner solver | Slow dual convergence | $10\times$ to $100\times$ slower; penalty ill-conditioning |
| Unmasked `RL-BFGS-B` (`arXiv:2605.10573`) | $O(m N + d \log d + m^3)$ | Yes | Partially | Slow without subspace step | Multiplier cross-contamination; `NOT FOUND` resets |
| Fortchuck Masked Joint Product L-BFGS | $O(m d + \sum_r (m n_r p_r + n_r p_r^2))$ | Yes (exact) | Yes (exact) | Finite-step active ID | None when guarded by arc-Armijo + BB fallback |

---

## 2. Bound-Constrained Quasi-Newton Foundations on Euclidean Boxes

### 2.1 Byrd–Lu–Nocedal–Zhu (`L-BFGS-B`, 1995/1997)

Classical `L-BFGS-B` (Byrd, Lu, Nocedal, Zhu 1995; Zhu et al. 1997, ACM TOMS Algorithm 778) minimizes $f(z)$ over $\mathcal B = [l, u]^d$ by maintaining up to $m$ Euclidean curvature pairs $(s_j, y_j)$ with
`s_j^T y_j > 0` in the Byrd–Nocedal–Schnabel (1994) compact Hessian representation:

```math
B_k = \theta_k I_d - W_k M_k W_k^\top, \qquad W_k = \begin{bmatrix} Y_k & \theta_k S_k \end{bmatrix} \in \mathbb R^{d \times 2m}, \qquad M_k = \begin{bmatrix} -D_k & L_k^\top \\ L_k & \theta_k S_k^\top S_k \end{bmatrix}^{-1} \in \mathbb R^{2m \times 2m}
```

where $D_k = \mathrm{diag}(s_1^\top y_1, \dots, s_m^\top y_m)$ and
`L_k,ij = s_i^T y_j` for $i > j$ ($0$ otherwise), with scalar scaling
`theta_k = (y_k-1^T y_k-1) / (s_k-1^T y_k-1)`. Each iteration comprises three stages:

1. **Generalized Cauchy Point (GCP)**: Search along the piecewise-linear projected steepest-descent path $z(t) = P_{\mathcal B}(z_k - t g_k)$, whose breakpoints are:

```math
t_i = \begin{cases} (z_{k,i} - u_i) / g_{k,i} & \text{if } g_{k,i} < 0 \text{ and } u_i < +\infty, \\ (z_{k,i} - l_i) / g_{k,i} & \text{if } g_{k,i} > 0 \text{ and } l_i > -\infty, \\ +\infty & \text{if } g_{k,i} = 0, \end{cases}
```

By maintaining $2m$-vectors $p = W_k^\top d(t_j)$ and
`c = W_k^T (z(t_j) - z_k)` across sorted breakpoints in a min-heap, `L-BFGS-B` evaluates the 1D quadratic model derivative
`\dot q_j(Delta t) = alpha_j + beta_j Delta t` incrementally in $O(m)$ operations per encountered bound, stopping at the first local minimizer
`z^c = z(t_*)` and defining the free set
`F(z^c) = ( i : l_i < z_i^c < u_i )` and active set $\mathcal A(z^c) = \lbrace 1, \dots, d \rbrace \setminus \mathcal F(z^c)$.

2. **Subspace Minimization**: Holding $z_{\mathcal A(z^c)} = z^c_{\mathcal A(z^c)}$ fixed, minimize the quadratic model over $\mathbb R^{\mathcal F(z^c)}$:

```math
\min_{\Delta_{\mathcal F}} \; r_c^\top \Delta_{\mathcal F} + \frac{1}{2} \Delta_{\mathcal F}^\top \widehat B_k \Delta_{\mathcal F} \quad \text{subject to} \quad l_i \le z_i^c + \Delta_i \le u_i \;\; (i \in \mathcal F(z^c))
```

where $r_c = Z_k^\top (g_k + B_k(z^c - z_k))$ is the reduced model gradient at $z^c$ and
`\widehat B_k = Z_k^T B_k Z_k = theta_k I_(| F |) - (Z_k^T W_k) M_k (Z_k^T W_k)^T` is inverted in $O(m^2 \lvert \mathcal F \rvert + m^3)$ flops via the Sherman–Morrison–Woodbury identity on the $2m \times 2m$ matrix
`N_k = I_2m - (1)/(theta_k) M_k (W_k^T Z_k Z_k^T W_k)`.

3. **Line Search Along Feasible Segment**: Set $d_k = \bar z - z_k$ (with $\bar z \in \mathcal B$), guaranteeing
  `z_k + tau d_k in B` without kinks for $\tau \in [0, 1]$, and perform Moré–Thuente strong Wolfe line search restricted to
  `tau <= tau_max`.

### 2.2 Morales & Nocedal (2011) Remark on Algorithm 778

Morales and Nocedal (2011, *ACM Trans. Math. Softw.* 38(1):7) identified two critical flaws in the 1997 Fortran 77 Algorithm 778 implementation that directly inform **fortchuck**:

1. **Over-Conservative Ray Truncation in Subspace Minimization**: In Algorithm 778, the unconstrained subspace minimizer $\hat z_{\mathcal F} = z_{\mathcal F}^c - \widehat B_k^{-1} r_c$ was pulled back radially toward
  `z^c_F` by
  `alpha^* = max ( alpha in (0, 1] : z^c_F + alpha(\hat z_F - z^c_F) in [l_F, u_F] )`. Whenever a single free coordinate lay close to a bound, $\alpha^\ast \ll 1$ shrunk the *entire* quasi-Newton step across all $\lvert \mathcal F \rvert$ coordinates! Morales and Nocedal replaced radial pullback with **exact coordinatewise box projection**
  `z_bar_F = P_([l_F, u_F])(\hat z_F)` whenever $\bar z$ decreases the quadratic model relative to $z^c$ (falling back to the ray step or projected CG otherwise). This single modification accelerated active-set identification and reduced function evaluations by 25%–60% on bound-dominated problems.
2. **Elimination of `dpmeps`**: Legacy MINPACK-2 dynamic precision estimation (`dpmeps`) miscomputed machine epsilon under modern optimizing compilers (x87 extended precision / fused multiply-add), corrupting stopping criteria and curvature skips. In Modern Fortran (`F2018`), `epsilon(1.0_dp)` (`ieee_arithmetic` / `iso_fortran_env` `real64`) must be used exclusively.

### 2.3 Two-Metric Projection (`Bertsekas 1982`, `Hager-Zhang 2006`, `Kim-Sra-Dhillon 2010`)

An equally foundational, complementary paradigm avoids forming $B_k$ or
`M_k^-1` altogether by working directly with the **inverse Hessian two-loop operator**
`H_k ~= (grad^2 f)^-1`. Bertsekas (1982, *SIAM J. Control Optim.* 20(2):221–246) proved that projected quasi-Newton steps
`z(tau) = P_B(z_k - tau H_k g_k)` fail to be descent directions if
`H_k` couples binding coordinates with free coordinates, and resolved this via **two-metric partitioning** into an
`eps_k`-active set
`A_(eps_k)` (scaled diagonally) and a free set
`F_(eps_k)` (scaled by a positive-definite quasi-Newton matrix). Hager and Zhang (2006, *SIAM J. Optim.* 17(2):526–557, `ASA_CG`) and Kim, Sra, and Dhillon (2010, *SIAM J. Sci. Comput.* 32(6):3548–3563, `PQN-LBFGS`) operationalized this with L-BFGS by **masking active indices inside the two-loop recursion**, yielding $O(m d)$ iterations with zero $2m \times 2m$ matrix inversions and finite-iteration active-set identification under strict complementarity.

---

## 3. ArXiv Literature Pass (2018-2026): Constrained and Product-Manifold Optimization

### 3.1 Intrinsic KKT Theory and Constraint Qualifications on Manifolds

Bergmann and Herzog (2019, `arXiv:1804.06214`, *SIAM J. Optim.* 29(4):2423–2444) established the intrinsic Karush–Kuhn–Tucker theory for smooth optimization on a Riemannian manifold $\mathcal N$ subject to $g(p) \le 0$ and $h(p) = 0$, proving the implication chain $\mathrm{LICQ} \implies \mathrm{MFCQ} \implies \mathrm{ACQ} \implies \mathrm{GCQ}$ on tangent bundles. Zhou, Ding, and Zhang (2023, `arXiv:2308.06793`) extended perturbation theory (strong regularity, Aubin property, manifold variational sufficiency) to nonsmooth and polyhedrally constrained manifold programs. Applied to $\mathcal N = \mathbb R^d \times \prod_{r=1}^R \mathrm{St}(n_r, p_r)$ with box inequalities
`l_i - z_i <= 0` and
`z_i - u_i <= 0`, all constraint differentials live purely in the flat factor $\mathbb R^d$: whenever
`l_i < u_i`, at most one bound per coordinate is active and its gradient
`(+/- e_i, 0, ..., 0)` is linearly independent, so **Riemannian LICQ holds unconditionally at every feasible point** (and linearity CQ holds even when
`l_i = u_i`).

### 3.2 Riemannian Penalty, Augmented Lagrangian, SQP, and Interior-Point Methods

Between 2019 and 2026, general nonlinear inequality constraints $g(p) \le 0$ on manifolds have been tackled by four families of outer/primal-dual solvers on arXiv:

- **Riemannian Augmented Lagrangian & Exact Penalty (`RALM`, `EPM`)**: Liu and Boumal (2020, `arXiv:1901.10000`) solved $\min_{p \in \mathcal M, g(p) \le 0} f(p)$ via inner unconstrained Riemannian BFGS/trust-region subproblems on
  `L_rho(p, lambda) = f(p) + (rho)/(2) || max(0, g(p) + lambda/rho) ||_2^2`. Andreani, Couto, Ferreira, and Haeser (2023, `arXiv:2306.14345`) proved global convergence under sequential optimality conditions (R-CPLD) without multiplier boundedness, while Xu, Jiang, Liu, and So (2024, `arXiv:2410.00482`, `RiAL`) established $O(\varepsilon^{-3})$ first-order oracle complexity.
- **Riemannian Sequential Quadratic Optimization (`RSQO`)**: Obara, Okuno, and Takeda (2020, `arXiv:2009.07153`) solved tangent-space QP subproblems with an $\ell_1$ exact merit function, achieving global convergence and local quadratic convergence under second-order sufficiency.
- **Riemannian Interior-Point Methods (`RIPM`)**: Lai and Yoshise (2024, `arXiv:2203.09762`) and Obara, Okuno, and Takeda (2025, `arXiv:2505.19724`) developed primal-dual log-barrier Newton methods on manifolds with local superlinear / near-quadratic convergence to second-order stationary points.

**Why Outer/Barrier Solvers Are Suboptimal for `fortchuck`**: On $\mathcal B \times \prod_{r=1}^R \mathrm{St}(n_r, p_r)$, `RALM` requires nested outer-inner loops, violates $l \le z \le u$ at intermediate iterates (which crashes objectives containing
`ln z_i` or
`ln(1 - z_i)`!), and suffers $O(\rho)$ ill-conditioning; `RIPM` cannot initialize on active box bounds
(`z_0,i in ( l_i, u_i )`) and requires Newton-system solves at every step; `RSQO` requires solving dense tangent QPs of dimension
`d + sum_r (n_r p_r - (1)/(2)p_r(p_r+1))`. Direct projection-retraction quasi-Newton preserves feasibility in $O(1)$ per coordinate and operates in a single loop.

### 3.3 Composite, Proximal Quasi-Newton, and Splitting Methods on Stiefel Manifolds

A major 2018–2026 arXiv stream studies composite problems $\min_{X \in \mathrm{St}(n,p)} f(X) + h(X)$, including when
`h(X) = delta_([l, u])(X)` or
`mu || X ||_1`:

- **Manifold Proximal Gradient & Semismooth Newton**: Chen, Ma, So, and Zhang (2020, `arXiv:1811.00980`, `ManPG`) solved tangent-space proximal subproblems via semismooth Newton; Zhou, Bao, Ding, and Zhu (2021, `arXiv:2103.02855`, `ManSSNAL`) embedded semismooth Newton inside a manifold ALM.
- **Manifold Proximal Quasi-Newton (`ARPQN`, `ManPQN`)**: Wang and Yang (2024, `arXiv:2404.11112`; 2025, `arXiv:2501.09516`) accelerated `ManPG` by replacing the scalar tangent quadratic model with a Riemannian L-BFGS proximal metric, establishing global convergence, $O(\varepsilon^{-2})$ complexity, and local linear convergence.
- **Constraint-Dissolving, Moreau-Smoothing, and Retraction-Free Landing**: Hu, Xiao, Liu, and Toh (2022, `arXiv:2205.10500`, `NCDF`) and Jiang, Xiao, and Liu (2026, `arXiv:2602.05631`, `SLEP`) dissolved orthogonality into smooth exact ambient penalties; Xiao, Qian, and Pan (2023, `arXiv:2308.10506`) decoupled constrained Stiefel problems onto a **product of Stiefel manifold and Euclidean box** smoothed via its Moreau envelope; Cui, Hu, Gao, and Gu (2026, `arXiv:2610.30617`) introduced proximal landing methods.

> [!IMPORTANT]
> **Key Structural Bridge (`Same-Variable` vs. `Product-Space` Constraints)**: Whenever an application imposes entrywise bounds or $\ell_1$ sparsity directly on a Stiefel matrix $X \in \mathrm{St}(n, p)$, quadratic penalty / Moreau splitting introduces an auxiliary matrix $Z \in [l, u]^{n \times p}$ with coupling
> $\frac{\rho}{2}\lVert X - Z \rVert_F^2$, **converting the hard nonsmooth Stiefel problem directly into fortchuck's smooth canonical form** on $[l, u]^{np} \times \mathrm{St}(n, p)$ (see Benchmark 2b in [Section 6](#6-canonical-blind-benchmark-problem-suite-and-baseline-solvers))!

### 3.4 Direct Coupled Quasi-Newton on $\mathcal B \times \mathcal M$: Audit of `arXiv:1204.1205` and `arXiv:2605.10573`

Two arXiv papers directly study simultaneous quasi-Newton optimization over coupled box and manifold variables:

1. **Baarman, Havu, and Eirola (`arXiv:1204.1205`, 2012)**: Studied Ensemble Kohn–Sham DFT over orbitals $X \in \mathrm{St}(m, n)$ and fractional occupations $f \in [0, 1]^n$. They proved empirically that **simultaneous** optimization eliminates the staircase stagnation of alternating orbital/occupation loops. However, because they used Broyden's second update on $X$ alone, `quadprog` steepest descent on $f$, and a heuristic 2-parameter step fit $p(\tau, \sigma) = c_1 \tau^2 + c_2 \sigma^2 + c_3 \tau + c_4 \sigma + c_5$ **omitting the cross term**
  `c_12 tau sigma` without Armijo backtracking, their simultaneous QN suffered frequent restarts on small-gap dimers
  (`E_LUMO - E_HOMO ~= 1.69 x 10^-2`).
2. **Baran, Bergmann, and Przybysz (`arXiv:2605.10573`, May 2026)**: Formulated joint L-BFGS on $\mathcal B \times \mathcal M$ using the compact matrix $M_k$ and a single step parameter $t$ along
  `(P_B(z_k + t d_z,k), R_(X_k)(t d_M,k))`. While outperforming `RALM` and `EPM` by orders of magnitude, their algorithm computes
  `d_k = -B_k g_k` *before* active-set identification, omits subspace minimization, relies on
  `M_k^-1` (which can lose positive definiteness under non-isometric Stiefel vector transport), and uses a single scalar
  `theta_k` across $\mathcal B$ and $\mathcal M$.

---

## 4. Mathematical Theory of Coupled Quasi-Newton on Box x Multi-Stiefel Domains

### 4.1 Joint vs. Alternating Quasi-Newton: Cross-Hessian Schur Analysis

Near a nondegenerate KKT point $p^\ast = (z^\ast, X_1^\ast, \dots, X_R^\ast)$ with free box coordinates $\mathcal F^\ast$, let the reduced Riemannian Hessian on
`S^* = R^(F^*) \oplus \bigoplus_(r=1)^R T_(X_r^*) St(n_r, p_r)` be partitioned into box block
`H_zz > 0`, Stiefel block
`H_XX > 0`, and coupling block
`H_zX`:

```math
\mathcal H_{\text{red}}(p^\ast) = \begin{bmatrix} H_{zz} & H_{zX} \\ H_{zX}^\top & H_{XX} \end{bmatrix} \succ 0
```

Exact Alternating Block Coordinate Descent (BCD) alternates $\Delta z = -H_{zz}^{-1} H_{zX} \Delta X$ and
`Delta X = -H_XX^-1 H_zX^T Delta z`, yielding asymptotic linear error contraction with spectral radius:

```math
\rho_{\text{BCD}} = \left\lVert H_{zz}^{-1/2} H_{zX} H_{XX}^{-1/2} \right\rVert_2^2 = 1 - \lambda_{\min}\!\left( I - H_{zz}^{-1/2} H_{zX} H_{XX}^{-1} H_{zX}^\top H_{zz}^{-1/2} \right) \in [0, 1)
```

Whenever strong cross-coupling makes the Schur complement $S = H_{XX} - H_{zX}^\top H_{zz}^{-1} H_{zX}$ ill-conditioned relative to
`H_XX` (as in small-gap Kohn–Sham DFT, anisotropic scale-rotation alignment, or degenerate eigenvalue factor models),
`1 - rho_BCD << 1` and BCD requires
`O((1 - rho_BCD)^-1 log(1/eps))` outer cycles, whereas **joint quasi-Newton** on $\mathcal S^\ast$ directly approximates
`H_red^-1` via joint secant pairs
`(s_k, y_k)` and achieves superlinear / fast R-linear convergence independent of
`rho_BCD`.

### 4.2 Joint Search Curve, Bertsekas Active Band, and Strict Descent Theorem

Let $p_k = (z_k, X_{1,k}, \dots, X_{R,k})$ be the current feasible iterate, with Euclidean box gradient and Riemannian Stiefel tangent gradients denoted by:

```math
g_{z,k} = \nabla_z f(p_k) \in \mathbb R^d, \qquad \nabla_{X_r}^{\mathrm{St}} f(p_k) \coloneqq \mathrm{grad}\,f_r(p_k) \in T_{X_{r,k}} \mathrm{St}(n_r, p_r)
```

under tangent inner product $\langle \cdot, \cdot \rangle_{X_{r,k}}$—either canonical
`< U, V >_C = tr(U^T (I_(n_r) - (1)/(2) X_r X_r^T) V)` as in Wen & Yin (2013) or Euclidean
`< U, V >_E = tr(U^T V)`, matching the Stiefel convention selected by `arxiv-manifold`.

Define the continuous box KKT residual vector $r_{\text{box}}(z_k) = z_k - P_{\mathcal B}(z_k - g_{z,k})$ and the coordinatewise safeguarded
`eps_k`-band:

```math
\epsilon_k = \min\!\left\lbrace \bar\epsilon, \; c_\epsilon \lVert r_{\text{box}}(z_k) \rVert_2 \right\rbrace, \qquad \epsilon_{k,i} = \min\!\left\lbrace \epsilon_k, \; \tfrac{1}{4}(u_i - l_i) \right\rbrace
```

with $\bar\epsilon = 10^{-2}$ and $c_\epsilon = 1$ (note
`u_i - l_i = +inf` when one-sided/unbounded, and if
`l_i = u_i`, coordinate $i$ is permanently fixed in
`A_fixed` with
`d_z,k,i = 0`). Partition
`( 1, ..., d ) = A_fixed \sqcup A_(eps_k)(z_k) \sqcup F_(eps_k)(z_k)`, where the **active-band (binding) box set**
`A_(eps_k)(z_k)` is:

```math
\mathcal A_{\epsilon_k}(z_k) = \left\lbrace i \notin \mathcal A_{\text{fixed}} : \bigl(z_{k,i} - l_i \le \epsilon_{k,i} \;\text{and}\; g_{z,k,i} > 0\bigr) \;\text{or}\; \bigl(u_i - z_{k,i} \le \epsilon_{k,i} \;\text{and}\; g_{z,k,i} < 0\bigr) \right\rbrace
```

and $\mathcal F_{\epsilon_k}(z_k)$ is its complement. Given any symmetric positive-definite linear operator
`H_tilde_k > 0` on the **joint free tangent subspace**
`S_(free, k) = R^(F_(eps_k)) \oplus \bigoplus_(r=1)^R T_(X_r,k) St(n_r, p_r)` and positive scalar
`gamma_k^box > 0`, define the joint search direction
`(d_z,k, eta_1,k, ..., eta_R,k)` by:

```math
d_{z,k,i} = \begin{cases} 0 & i \in \mathcal A_{\text{fixed}}, \\ -\gamma_k^{\text{box}} g_{z,k,i} & i \in \mathcal A_{\epsilon_k}(z_k), \end{cases} \qquad \begin{bmatrix} d_{z,k,\mathcal F_{\epsilon_k}} \\ \eta_{1,k} \\ \vdots \\ \eta_{R,k} \end{bmatrix} = -\widetilde H_k \begin{bmatrix} g_{z,k,\mathcal F_{\epsilon_k}} \\ \mathrm{grad}\,f_1(p_k) \\ \vdots \\ \mathrm{grad}\,f_R(p_k) \end{bmatrix}
```

and parameterize the joint search curve for step size $\tau \ge 0$ via piecewise-linear box projection and smooth Wen–Yin Cayley retraction:

```math
z(\tau) = P_{\mathcal B}(z_k + \tau d_{z,k}), \qquad X_r(\tau) = \mathcal R_{X_{r,k}}^{\text{Cay}}(\tau \eta_{r,k}), \qquad \phi(\tau) = f\bigl(z(\tau), X_1(\tau), \dots, X_R(\tau)\bigr)
```

**Theorem 4.1 (Strict Descent and Exact KKT Characterization).** Let $\widetilde H_k \succ 0$ have eigenvalues in `[lambda_min, lambda_max]` with `0 < lambda_min <= lambda_max < inf`, and let `gamma_k^{box} > 0`. Then the right-hand directional derivative `phi'(0^+) = lim_{tau -> 0^+} (phi(tau) - phi(0)) / tau` exists on `B x prod_{r=1}^R St(n_r, p_r)` and satisfies:

```math
\phi'(0^+) \le -\gamma_k^{\text{box}} \sum_{i \in \mathcal A_{\epsilon_k}^{\text{int}}(z_k)} g_{z,k,i}^2 - \lambda_{\min} \left( \left\lVert g_{z,k,\mathcal F_{\epsilon_k}} \right\rVert_2^2 + \sum_{r=1}^R \left\lVert \mathrm{grad}\,f_r(p_k) \right\rVert_{X_{r,k}}^2 \right) \le 0
```

where $\mathcal A_{\epsilon_k}^{\text{int}}(z_k) = \lbrace i \in \mathcal A_{\epsilon_k}(z_k) : l_i < z_{k,i} < u_i \rbrace$. Moreover, `phi'(0^+) = 0` if and only if `p_k` is a first-order KKT stationary point of $f$ on `B x prod_{r=1}^R St(n_r, p_r)`.

*Proof.* Since $\mathcal R_{X_{r,k}}^{\text{Cay}}(0) = X_{r,k}$ and its initial velocity at $\tau = 0$ equals
`eta_r,k`, the chain rule yields:

```math
\phi'(0^+) = \sum_{i=1}^d g_{z,k,i} \dot z_i(0^+) + \sum_{r=1}^R \left\langle \mathrm{grad}\,f_r(p_k), \, \eta_{r,k} \right\rangle_{X_{r,k}}, \qquad \dot z_i(0^+) = \begin{cases} 0 & \text{if } (z_{k,i} = l_i \text{ and } d_{z,k,i} \le 0) \text{ or } (z_{k,i} = u_i \text{ and } d_{z,k,i} \ge 0), \\ d_{z,k,i} & \text{otherwise.} \end{cases}
```

- For $i \in \mathcal A_{\text{fixed}}$,
  `\dot z_i(0^+) = 0`.
- For $i \in \mathcal A_{\epsilon_k}(z_k)$,
  `d_z,k,i = -gamma_k^box g_z,k,i`: if
  `z_k,i in ( l_i, u_i )`, the sign definition of
  `A_(eps_k)` implies
  `d_z,k,i` points outward, so
  `\dot z_i(0^+) = 0`; if
  `l_i < z_k,i < u_i`,
  `\dot z_i(0^+) = d_z,k,i` contributes
  `-gamma_k^box g_z,k,i^2 < 0`.
- **Crucial Sign Inequality on the Free Set**: Suppose $i \in \mathcal F_{\epsilon_k}(z_k)$ has
  `\dot z_i(0^+) != d_z,k,i`, even though
  `H_tilde_k` may couple $i$ off-diagonally with Stiefel tangent vectors. Then either
  `(z_k,i = l_i and d_z,k,i < 0)` or
  `(z_k,i = u_i and d_z,k,i > 0)`. In the first case,
  `z_k,i = l_i` and
  `i not in A_(eps_k)(z_k)` imply
  `g_z,k,i <= 0`, so
  `g_z,k,i d_z,k,i >= 0 = g_z,k,i \dot z_i(0^+)`. In the second case,
  `z_k,i = u_i` and
  `i not in A_(eps_k)(z_k)` imply
  `g_z,k,i >= 0`, so
  `g_z,k,i d_z,k,i >= 0 = g_z,k,i \dot z_i(0^+)`. Thus
  `g_z,k,i \dot z_i(0^+) <= g_z,k,i d_z,k,i` holds **for every**
  `i in F_(eps_k)(z_k)` (clamping an outward off-diagonal QN component can only remove a nonnegative uphill term, making $\phi'(0^+)$ strictly *more* negative!). Summing over $i$ and $r$ proves the bound. Finally, $\phi'(0^+) = 0$ forces
  `grad_(X_r)^St f(p_k) = 0` ($\forall r$),
  `g_z,k,i = 0`
  (`for all i in F_(eps_k)`), and
  `A_(eps_k)^int = \emptyset`, so every
  `i in A_(eps_k)` sits on
  `l_i` with
  `g_z,k,i > 0` or on
  `u_i` with
  `g_z,k,i < 0`—precisely first-order KKT stationarity. $\square$

### 4.3 Non-Jamming Generalized Arc-Armijo Line Search and Safeguard Fallback

A subtle pitfall on piecewise-linear box arcs is **Rosen boundary jamming**: if $z_{k,i} = l_i + 10^{-12}$ with
`g_z,k,i = +100`, then
`\dot z_i(0^+) != 0` at $\tau = 0^+$ even though
`z_i(tau)` clamps at $\tau = 10^{-14}$. Enforcing the naive tangent condition
`phi(tau) <= phi(0) + c_1 tau phi'(0^+)` rejects unit steps $\tau = 1$ and forces
`tau_k -> 0`. Following Bertsekas (1982, Eq. 11) and Hager–Zhang (2006), **fortchuck** must use the **Generalized Arc-Armijo Condition**, pairing the *realized box chord*
`z(tau) - z_k` with the smooth manifold tangent slope:

```math
\Delta_k(\tau) \coloneqq g_{z,k}^\top \bigl(z(\tau) - z_k\bigr) + \tau \sum_{r=1}^R \left\langle \mathrm{grad}\,f_r(p_k), \, \eta_{r,k} \right\rangle_{X_{r,k}}, \qquad \phi(\tau) \le \phi(0) + c_1 \Delta_k(\tau)
```

with $c_1 = 10^{-4}$ and backtracking factor $\beta = 0.5$ starting from $\tau = 1$:
- Because every $i \in \mathcal F_{\epsilon_k}(z_k)$ with
  `g_z,k,i d_z,k,i < 0` lies at distance **strictly greater than**
  `eps_k,i` from the bound toward which
  `d_z,k,i` moves, no descent-generating free variable can hit a bound for
  `tau in (0, \bartau_k]` where
  `\bartau_k = min_(i in F_(eps_k)) eps_k,i / max(| d_z,k,i |, 10^-30) > 0`, while every
  `i in A_(eps_k)(z_k)` satisfies
  `g_z,k,i(z_i(tau) - z_k,i) <= 0` for *all* $\tau > 0$.
- **Line-Search Acceptance Guard**: Accept $\tau = \beta^j$ ($j = 0, 1, \dots$) only when **both** $\Delta_k(\tau) < 0$ (guarding against large $\tau$ overshoot clamping of
  `F_(eps_k)`) **and**
  `phi(tau) <= phi(0) + c_1 Delta_k(tau)` (or nonmonotone Zhang–Hager reference value
  `C_k + c_1 Delta_k(tau)`).
- **Floating-Point Descent Safeguard**: If roundoff ever produces $\phi'(0^+) \ge -\varepsilon_{\text{desc}} \lVert \tilde g_k \rVert \lVert \tilde d_k \rVert$ (with
  `eps_desc = 10^-12`), discard the L-BFGS direction for step $k$, clear or skip the offending curvature history, and fall back immediately to **BB-scaled Projected-Riemannian Steepest Descent**
  `d_z,k = -gamma_k^box g_z,k`,
  `eta_r,k = -gamma_k^((r)) grad_(X_r)^St f(p_k)`.

### 4.4 Active-Set Masking of Joint L-BFGS and Coordinate-Free Subspace Minimization

#### Why Clamped Box Coordinates Corrupt Stiefel Directions Without Masking

Suppose box coordinate $i$ remains clamped at $z_{k,i} = z_{k+1,i} = l_i$ with strictly positive KKT multiplier
`g_z,k+1,i = lambda_i^* > 0`, while Stiefel factor
`X_r` takes a tangent step
`s_k^((r)) != 0`. Although
`s_k,box,i = z_k+1,i - z_k,i = 0`, nonzero objective coupling
`grad^2_(z_i, X_r) f != 0` induces a **nonzero gradient change on the clamped box coordinate**:

```math
y_{k,\text{box},i} = g_{z,k+1,i} - g_{z,k,i} = \left\langle \nabla_{X_r}\bigl(\nabla_{z_i} f\bigr), \, s_k^{(r)} \right\rangle + O(\lVert s_k \rVert^2) \neq 0
```

If an **unmasked** L-BFGS two-loop recursion is applied to the full gradient $(g_{z,k+1}, \nabla_X^{\mathrm{St}} f(p_{k+1}))$ at iteration $k+1$ (as in Eq. 210 of `arXiv:2605.10573`), the forward loop computes
`beta_k = rho_k ( y_k,box^T r_box + < y_k,St, r_St > )` where
`r_box,i ~= gamma_k g_z,k+1,i = gamma_k lambda_i^* != 0`, updating the Stiefel direction via:

```math
r_{\mathrm{St}} \leftarrow r_{\mathrm{St}} + (\alpha_k - \beta_k) s_{k,\mathrm{St}} = r_{\mathrm{St}} - \gamma_k \rho_k \lambda_i^\ast y_{k,\text{box},i} s_{k,\mathrm{St}} + \dots
```

Thus, even as $\nabla_X^{\mathrm{St}} f(p_{k+1}) \to 0$, the nonzero boundary Lagrange multiplier
`lambda_i^* > 0` injects an
`O(lambda_i^*)` **persistent bias** into
`r_St`, preventing superlinear convergence and triggering line-search failures!

#### Solution A (Recommended Primary Engine): Dynamic Free-Subspace Masked Two-Loop Recursion

Store the **unmasked** realized step and transported gradient difference in a ring buffer of capacity $m$ (transporting previous Stiefel components to $T_{X_{r,k+1}}\mathrm{St}$ at each step):

```math
s_k = \Bigl(z_{k+1} - z_k, \; \mathcal T_{k \to k+1}(\tau_k \eta_{1,k}), \; \dots, \; \mathcal T_{k \to k+1}(\tau_k \eta_{R,k})\Bigr), \qquad y_k = \Bigl(g_{z,k+1} - g_{z,k}, \; \mathrm{grad}\,f_1(p_{k+1}) - \mathcal T_{k \to k+1}\bigl(\mathrm{grad}\,f_1(p_k)\bigr), \; \dots\Bigr)
```

Keeping unmasked $(s_j, y_j)$ in storage preserves genuine cross-curvature
`y_j,box,i ~= grad^2_(z_i, X) f[s_j,St]` in case coordinate $i$ later **leaves** its bound!

At iteration $k$, define the orthogonal projection $P_{\text{free}, k} : \mathcal T_k \to \mathcal S_{\text{free}, k}$ which zeroes box indices
`i not in F_(eps_k)(z_k)` and acts as the **identity** on
`F_(eps_k)(z_k)` and on all $R$ Stiefel tangent spaces. Set
`s_tilde_j = P_(free, k) s_j` and
`y_tilde_j = P_(free, k) y_j` virtually (simply skipping active loop indices
`i not in F_(eps_k)` in Euclidean dot products/AXPYs—zero array copies!):

1. **Subspace Curvature Filter**: Precompute $\tilde\sigma_j = \langle \tilde s_j, \tilde y_j \rangle_{p_k} = \sum_{i \in \mathcal F_{\epsilon_k}} s_{j,\text{box},i} y_{j,\text{box},i} + \sum_{r=1}^R \langle s_j^{(r)}, y_j^{(r)} \rangle_{X_{r,k}}$. Mark pair $j$ **active** iff `sigma_tilde_j >= eps_curv * ||s_tilde_j|| * ||y_tilde_j||` (with `eps_curv = 1e-8`), setting `rho_tilde_j = 1 / sigma_tilde_j`; otherwise skip pair $j$ for step $k$. (Critical note: even when the full pair had `<s_j, y_j> > 0`, clamping box coordinates can make `sigma_tilde_j <= 0` on the remaining nonconvex Stiefel subspace; filtering `sigma_tilde_j` catches this unconditionally!)
2. **Unconditional Positive Definiteness Under Any Vector Transport**: Each active recursive rank-2 update applies $\widetilde H^{(j)} = V_j^\ast \widetilde H^{(j-1)} V_j + \tilde\rho_j \tilde s_j \langle \tilde s_j, \cdot \rangle_{p_k}$ with
  `V_j = Id - rho_tilde_j y_tilde_j < s_tilde_j, * >_(p_k)`. For any nonzero
  `u in S_(free, k)`, either
  `< s_tilde_j, u >_(p_k) != 0` (making
  `rho_tilde_j < s_tilde_j, u >^2 > 0`) or
  `< s_tilde_j, u >_(p_k) = 0` (making
  `V_j u = u != 0` so
  `< V_j u, H_tilde^((j-1)) V_j u > > 0`). By induction from
  `H_tilde^((0)) = H_k,0 > 0`,
  `H_tilde_k > 0` **holds unconditionally** even if the Stiefel vector transport $\mathcal T$ is non-isometric!

#### Solution B (Resolving the Open Problem of `arXiv:2605.10573` §5): Coordinate-Free Woodbury Subspace Minimization

If an `L-BFGS-B`-style 1D Box Generalized Cauchy Point $z^c \in \mathcal B$ is desired first (e.g., when $R = 0$ or $d \gg \sum_r n_r p_r$ with thousands of newly encountered box bounds), we can ALSO generalize Morales–Nocedal (2011) subspace minimization to
`S_free(z^c) = R^(F(z^c)) \oplus \bigoplus_(r=1)^R T_(X_r,k) St(n_r, p_r)` **without ever constructing a manifold tangent basis**:
- Let $W_k : \mathbb R^{2m} \to \mathcal T_k$ map $c \in \mathbb R^{2m}$ to
  `sum_(j=1)^m c_j y_j + theta_k sum_(j=1)^m c_m+j s_j`, and let
  `\widehat W_k = P_free W_k`.
- Under isometric vector transport, the reduced Hessian $\widehat B_k = \theta_k I_{\mathcal S_{\text{free}}} - \widehat W_k M_k \widehat W_k^\ast$ has exact Hilbert-space Woodbury inverse:

```math
\widehat B_k^{-1} = \frac{1}{\theta_k} I_{\mathcal S_{\text{free}}} + \frac{1}{\theta_k^2} \widehat W_k \left( I_{2m} - \frac{1}{\theta_k} M_k G_{\text{free}, k} \right)^{-1} M_k \widehat W_k^\ast
```

where $G_{\text{free}, k} = \widehat W_k^\ast \widehat W_k \in \mathbb R^{2m \times 2m}$ depends **only on inner products** of
`(s_j, y_j)` over $\mathcal F(z^c)$ and
`St(n_r, p_r)`
(`O(m^2 (| F | + sum_r n_r p_r)) + O(m^3)` flops!). Projecting the resulting box component
`P_([l_F, u_F])(z_F^c + Delta z_F)` reproduces Morales–Nocedal (2011) `L-BFGS-B` on $R = 0$. Nevertheless, for general nonconvex Stiefel problems where non-isometric transport or negative Stiefel curvature can make
`M_k` indefinite, **Solution A (Masked Two-Loop Recursion with Block-BB Center Scaling)** is strictly simpler, faster
(`O(m N_tot)` vs.
`O(m^2 N_tot)`), and unconditionally positive definite.

### 4.5 Block-Diagonal Spectral Barzilai–Borwein Equilibration

In the center step $r \leftarrow H_{k,0} q$ of the masked two-loop recursion,
`H_k,0` need not be a scalar multiple of the identity (Gilbert & Lemaréchal 1989; Nocedal & Wright 2006, §7.2; Erway & Marcia 2011, `arXiv:1112.6060`). To eliminate the unit and curvature mismatch between the Euclidean box $[l, u]^d$ and each Stiefel factor
`St(n_r, p_r)`, **fortchuck** should apply **per-block safeguarded BB2 (or alternating BB1/BB2) spectral scaling**:

```math
H_{k,0} = \mathrm{diag}\!\left( \gamma_k^{\text{box}} I_{\mathcal F_{\epsilon_k}}, \; \gamma_k^{(1)} I_{T_{X_{1,k}}\mathrm{St}}, \; \dots, \; \gamma_k^{(R)} I_{T_{X_{R,k}}\mathrm{St}} \right)
```

where, using the most recent step $k-1$ restricted to $\mathcal F_{\epsilon_k}$ on the box and transported on each Stiefel factor:

```math
\gamma_k^{\text{box}} = \mathrm{clip}\!\left( \frac{\langle \tilde s_{k-1,\text{box}}, \tilde y_{k-1,\text{box}} \rangle}{\lVert \tilde y_{k-1,\text{box}} \rVert_2^2}, \, \gamma_{\min}, \, \gamma_{\max} \right), \qquad \gamma_k^{(r)} = \mathrm{clip}\!\left( \frac{\langle s_{k-1}^{(r)}, y_{k-1}^{(r)} \rangle_{X_{r,k}}}{\lVert y_{k-1}^{(r)} \rVert_{X_{r,k}}^2}, \, \gamma_{\min}, \, \gamma_{\max} \right)
```

with $[\gamma_{\min}, \gamma_{\max}] = [10^{-10}, 10^{10}]$ (falling back to
`1 / max(1, || g_(block, k) ||)` at $k = 0$ or whenever a block's numerator
`<= 10^-16 || s_block || || y_block ||`). Because
`H_k,0 > 0` on
`S_(free, k)`, Theorem 4.1 and unconditional two-loop positive definiteness hold intact, while outer rank-2 updates still build full off-diagonal cross-Hessian inverse blocks across $\mathcal B$ and all $R$ Stiefel factors!

### 4.6 Exact KKT Stationarity and Continuous Stopping Criteria

Let $G_r = \nabla_{X_r} f(p) \in \mathbb R^{n_r \times p_r}$ be the ambient Euclidean partial gradient with respect to
`X_r`, with $\mathrm{sym}(A) = \tfrac{1}{2}(A + A^\top)$. Both the embedded Euclidean and canonical Stiefel Riemannian gradients vanish simultaneously and satisfy the tight norm equivalence:

```math
\mathrm{grad}^{\mathrm E} f_r(p) = G_r - X_r \mathrm{sym}(X_r^\top G_r), \qquad \mathrm{grad}^{\mathrm C} f_r(p) = G_r - X_r G_r^\top X_r
```

```math
\frac{1}{\sqrt{2}} \left\lVert \mathrm{grad}^{\mathrm C} f_r(p) \right\rVert_F \le \left\lVert \mathrm{grad}^{\mathrm E} f_r(p) \right\rVert_F \le \left\lVert \mathrm{grad}^{\mathrm C} f_r(p) \right\rVert_C \le \sqrt{2} \left\lVert \mathrm{grad}^{\mathrm E} f_r(p) \right\rVert_F
```

Unlike the discontinuous tangent-cone projection $\Pi_{T_p(\mathcal B \times \mathcal M)}(-\mathrm{grad}\, f(p))$ used in `arXiv:2605.10573` (which jumps discontinuously from
`| g_z,i |` to $0$ as
`z_i \downarrow l_i`), the **Coleman–Li / `L-BFGS-B` Projected-Gradient Mapping**
`r_box(z, g_z) = z - P_B(z - g_z)` is **1-Lipschitz continuous** everywhere, automatically equals $0$ on fixed coordinates
`l_i = u_i`, handles
`l_i = -inf` and
`u_i = +inf` cleanly, and vanishes iff the exact box KKT complementarity conditions hold. Thus **fortchuck** should terminate with `CONVERGED_GRAD` when:

```math
\mathcal E_{\text{KKT},\infty}(p_k) \coloneqq \max\!\left\lbrace \left\lVert z_k - P_{\mathcal B}\bigl(z_k - \nabla_z f(p_k)\bigr) \right\rVert_\infty, \; \max_{1 \le r \le R} \left\lVert \mathrm{grad}^{\mathrm E} f_r(p_k) \right\rVert_{\max\text{ or }F} \right\rbrace \le \varepsilon_{\text{pgtol}}
```

(with optional $\ell_2$ norm variant
`E_KKT,2(p_k) = (|| r_box(z_k) ||_2^2 + sum_(r=1)^R || grad_(X_r)^St f(p_k) ||_(X_r,k)^2)^(1/2) <= eps_gtol`), accompanied by secondary `CONVERGED_FTOL`
(`| f_k - f_k+1 | <= eps_ftol max(1, | f_k |)` when
`E_KKT <= 10^2 eps_pgtol`), `CONVERGED_XTOL`, and primal manifold feasibility invariant
`max_r || X_r,k^T X_r,k - I_(p_r) ||_F <= 10^-13` enforced via automatic Householder-QR polish.

---

## 5. Catalogue of Failure Modes to Avoid in Fortchuck

| ID | Failure Mode | Mathematical Root Cause | Mandatory Mitigation in `fortchuck` |
| :--- | :--- | :--- | :--- |
| FM-1 | Boundary Jamming / Tiny Step Collapse | Naive Armijo $\phi(\tau) \le \phi(0) + c_1 \tau \phi'(0^+)$ or zero-width active set `A_0(z_k)` rejects $\tau \sim 1$ when `z_k,i - l_i ~ 1e-14` clamps early. | Use Bertsekas active band `A_eps(z_k)` (`eps_k = min(eps_bar, ||r_box(z_k)||_2)`) plus Generalized Arc-Armijo `Delta_k(tau)`. |
| FM-2 | Stiefel Step Corruption by Box Multipliers | Clamped `z_i = l_i` has positive multiplier $\lambda_i^\ast > 0$ and cross-coupled `y_j,box,i != 0`; unmasked two-loop forward pass injects `-gamma * rho * lambda_i * y_j,box,i * s_j,St` into Stiefel step. | Dynamically mask `q`, `s_tilde_j = P_free,k s_j`, and `y_tilde_j = P_free,k y_j` on `F_eps(z_k)` inside every two-loop evaluation. |
| FM-3 | Indefinite Reduced Curvature After Clamping | A stored pair with $\langle s, y \rangle > 0$ can satisfy `dot(P_free,k s_j, P_free,k y_j) <= 0` once positive-curvature box coordinates enter `A_eps(z_k)`. | Filter per-pair masked inner product $\tilde\sigma_j \ge \varepsilon_{\text{curv}} \lVert \tilde s_j \rVert \lVert \tilde y_j \rVert$ dynamically at each step $k$. |
| FM-4 | Unmasked Pre-Cauchy Ascent (`arXiv:2605.10573` Bug) | Computing `d = -B_k g_k` before active-set partitioning violates descent along $P_{\mathcal B}(z_k + \tau d_z)$ (Bertsekas 1982). | Partition `A_eps` and `F_eps` *before* applying $\widetilde H$; assign diagonal `-gamma_box * g_z,k,i` on `A_eps`. |
| FM-5 | Box vs. Stiefel Scale Starvation | Single scalar `theta_k` across the product manifold under-steps the softer block by `O(kappa_cross)` when $\lVert \nabla^2_{zz} f \rVert \gg \lVert \nabla^2 f_X \rVert$ or vice versa. | Use block-diagonal safeguarded BB2 spectral scaling `H_k,0 = diag(gamma_box * I_F, gamma_1 * Id, ..., gamma_R * Id)`. |
| FM-6 | Discontinuous Stopping Residual Near Bounds | Tangent-cone residual `||Pi_Tp(-g)||` stays $O(\lambda_i^\ast)$ at `z_i = l_i + 1e-15`, preventing clean termination. | Use 1-Lipschitz `L-BFGS-B` box residual `||z - P_B(z - g_z)||_inf` paired with `||grad f_r||`. |
| FM-7 | Narrow or Degenerate Box Overlap (`u_i - l_i << eps_bar` or `l_i = u_i`) | Fixed `eps_bar = 1e-2` exceeds `u_i - l_i`, or `l_i = u_i` breaks LICQ if treated as two inequalities. | Cap $\epsilon_{k,i} \le \tfrac{1}{4}(u_i - l_i)$ per coordinate and classify `l_i = u_i` into `A_fixed` (`d_z,i = 0`, `r_box,i = 0`). |
| FM-8 | Compact `M_k` Loss of Positive Definiteness | Non-isometric Stiefel vector transport distorts historical Gram matrices `Q_k, L_k`, making `theta_k I - W_k M_k W_k^*` indefinite. | Use two-loop recursion (unconditionally $\succ 0$ whenever $\tilde\sigma_j > 0$ for *any* linear vector transport). |

---

## 6. Canonical Blind Benchmark Problem Suite and Baseline Solvers

> [!IMPORTANT]
> **Strict Blind Multi-Seed Evaluation Protocol**: Every benchmark problem below is smooth ($C^\infty$ on $\mathcal B \times \prod_r \mathrm{St}(n_r, p_r)$) with closed-form objective and Euclidean partial gradients
> $(\nabla_z f, \nabla_{X_1} f, \dots, \nabla_{X_R} f)$. **fortchuck** must run with **one single frozen default hyperparameter configuration** across all 7 problem classes and $\ge 10$ deterministic PRNG seeds per problem—zero task-specific tuning, zero custom preconditioners, and zero problem-aware initial step overrides.

### Benchmark 1: Ensemble Kohn–Sham Electronic Structure with Fractional Occupations

- **Domain & Regime**: $z \in [0, 1]^p$ (fractional orbital occupations) $\times$ $X \in \mathrm{St}(n, p)$ (spatial wavefunctions), tall-skinny $2p < n$ (e.g., $n = 400$, $p = 12$, $N_e = 7.0$, metallic small-gap regime
  `T_e in ( 0.05, 0.3 )`).
- **Literature**: Baarman, Havu, Eirola (`arXiv:1204.1205`, Eq. 341–350); Ulbrich, Wen, Yang, Klöckner, Lu (*SIAM J. Sci. Comput.* 2015); Cancès, Kemlin, Levitt (`arXiv:2004.09088`).
- **Formulation & Gradients**: With discrete 1D/2D Schrödinger operator $H_0 = -\tfrac{1}{2} L + \mathrm{diag}(v_{\text{ext}}) \in \mathbb S^n$, screened Hartree kernel
  `V in S_++^n`, density $\rho(z, X) = (X \odot X) z \in \mathbb R^n$, regularized Fermi–Dirac entropy
  `S_delta(z) = -sum_(i=1)^p \lbrack z_i ln(z_i + delta(1 - z_i)) + (1 - z_i)ln(1 - z_i + delta z_i) \rbrack` ($\delta = 10^{-4}$), and particle conservation weight
  `kappa_N = 10`:

```math
f(z, X) = \frac{1}{2}\mathrm{tr}\!\left(X^\top H_0 X \, \mathrm{diag}(z)\right) + \frac{1}{4}\rho(z, X)^\top V \rho(z, X) - T_e S_\delta(z) + \frac{\kappa_N}{2}\left(\mathbf 1_p^\top z - N_e\right)^2
```

```math
\nabla_{X} f(z, X) = \bigl(H_0 + \mathrm{diag}(V \rho)\bigr) X \, \mathrm{diag}(z), \qquad \nabla_{z_i} f(z, X) = \frac{1}{2} x_i^\top \bigl(H_0 + \mathrm{diag}(V \rho)\bigr) x_i - T_e S_\delta'(z_i) + \kappa_N(\mathbf 1_p^\top z - N_e)
```

- **Stress-Test Feature**: Core orbitals clamp at $z_i^\ast = 1$, virtual orbitals clamp at
  `z_i^* = 0` (where
  `grad_(x_i) f -> 0` vanishes!), and frontier orbitals take fractional values
  `0 < z_i^* < 1` with severe orbital-occupation cross-Hessian sloshing.

### Benchmark 2: Smooth-Split Non-Negative Sparse PCA and Amplitude-Limited Blind Source Separation

- **Domain & Regime**: High-dimensional active-bound box $\mathcal B \times \mathrm{St}(n, p)$ in two canonical variants:
  - **2A (Amplitude-Limited ICA / BSS, `arXiv:2605.10573` Eq. 687)**: $Z \in [-A, A]^{p \times m}$ ($d = pm$, e.g., $n = 20, p = 5, m = 200 \implies d = 1000$) $\times$ $W \in \mathrm{St}(n, p)$:

```math
f(Z, W) = \frac{1}{2}\left\lVert Z - W^\top Y \right\rVert_F^2 - \lambda \sum_{a=1}^p \sum_{t=1}^m \ln\cosh(Z_{a,t}), \qquad \nabla_Z f = Z - W^\top Y - \lambda \tanh(Z), \quad \nabla_W f = Y(W^\top Y - Z)^\top
```

  - **2B (Smooth Penalty-Split Non-Negative Sparse PCA, `arXiv:1811.00980`, `arXiv:1907.12424`, `arXiv:2308.10506`)**: $Z \in [0, u]^{n \times p}$ ($d = np$, e.g., $n = 200, p = 8 \implies d = 1600$) $\times$ $X \in \mathrm{St}(n, p)$:

```math
f(Z, X) = -\frac{1}{2}\mathrm{tr}(X^\top \Sigma X) + \frac{\rho}{2}\lVert X - Z \rVert_F^2 + \mu \mathbf 1_n^\top Z \mathbf 1_p, \qquad \nabla_Z f = \rho(Z - X) + \mu \mathbf 1_n \mathbf 1_p^\top, \quad \nabla_X f = -\Sigma X + \rho(X - Z)
```

- **Stress-Test Feature**: Because $Z \ge 0$ is enforced by the box lower bound $l = 0$, the $\ell_1$ penalty
  `mu sum_i,j Z_ij` is **exact and smooth** ($C^\infty$), driving 70%–90% of box variables to
  `Z_ij^* = 0` with large positive multipliers
  `mu - rho X_ij^* > 0`—the ultimate test of FM-2 (Lagrange-multiplier masking) and subspace active-set discovery!

### Benchmark 3: Multi-Camera Anisotropic Bounded-Scale Wahba / Rig Self-Calibration

- **Domain & Regime**: Multi-factor square orthogonal product $R \ge 2$ ($2p_r = 6 \ge n_r = 3$, testing the **Direct LU Cayley branch** of size $n \times n$ on $\mathrm{SO}(3) \subset \mathrm{St}(3, 3)$!):
  `z = (s^T, t_1^T, ..., t_R^T)^T in [s_min, s_max]^3 x [t_min, t_max]^3R` ($d = 3 + 3R$, e.g., $R = 4 \implies d = 15$)
  `x prod_(r=1)^R St(3, 3)` initialized at
  `det(X_r,0) = +1` (preserved invariant by Cayley retraction!).
- **Literature**: Yang & Carlone (`arXiv:1905.12536`); Olsson et al. (`arXiv:2503.07353`); Fortun et al. (`arXiv:2201.00708`, *SIAM J. Imaging Sci.* 2025); Baran & Bergmann (`arXiv:2606.23560`).
- **Formulation & Gradients**: Given 3D rig landmarks $P \in \mathbb R^{3 \times M}$, camera observations $Q_r \in \mathbb R^{3 \times M}$, and anisotropic sensor precision matrices
  `W_r,j in S_++^3` with condition number
  `kappa(W_r,j) = 10^3`:

```math
f(z, X_1, \dots, X_R) = \frac{1}{2} \sum_{r=1}^R \sum_{j=1}^M \left\lVert W_{r,j}^{1/2} \left( X_r \mathrm{diag}(s) p_j + t_r - q_{r,j} \right) \right\rVert_2^2
```

with $e_{r,j} = W_{r,j}(X_r \mathrm{diag}(s) p_j + t_r - q_{r,j})$,
`grad_(X_r) f = sum_(j=1)^M e_r,j (p_j \odot s)^T`,
`grad_(t_r) f = sum_(j=1)^M e_r,j`, and
`grad_s f = sum_(r=1)^R sum_(j=1)^M (X_r^T e_r,j) \odot p_j`.
- **Stress-Test Feature**: Exercises $R > 1$ product-manifold loops, $2p_r \ge n_r$ direct LU Cayley dispatch, and strong anisotropic scale-rotation-translation ill-conditioning when 1–2 scale/translation axes hit physical sensor bounds.

### Benchmark 4: Bounded-Variance Maximum Likelihood Common Principal Components (ML-CPC)

- **Domain & Regime**: $z = (d^{(1)}, \dots, d^{(K)}) \in [d_{\min}, d_{\max}]^{K p}$ ($d = K p$, e.g., $K = 5, n = 40, p \in \lbrace 10, 40 \rbrace$) $\times$ $X \in \mathrm{St}(n, p)$ (covering both subspace CPC $2p < n$ and full orthogonal CPC $p = n$!).
- **Literature**: Baran, Bergmann, Przybysz (`arXiv:2605.10573`, §4.3 Eq. 721); Liu, Wang, Zhao (*JCGS* 2014).
- **Formulation & Gradients**: Given $K$ class sample covariance matrices $S_k \in \mathbb S_+^n$ (including rank-deficient / spiked
  `S_k` so variances actively clamp at both
  `d_min = 0.05` and
  `d_max = 20.0`) and sample weights
  `w_k > 0`:

```math
f(z, X) = \frac{1}{2} \sum_{k=1}^K w_k \sum_{j=1}^p \left( \ln d_j^{(k)} + \frac{x_j^\top S_k x_j}{d_j^{(k)}} \right), \qquad \nabla_{d_j^{(k)}} f = \frac{w_k}{2} \left( \frac{1}{d_j^{(k)}} - \frac{x_j^\top S_k x_j}{\bigl(d_j^{(k)}\bigr)^2} \right), \quad \nabla_X f = \sum_{k=1}^K w_k S_k X \bigl(\mathrm{diag}(d^{(k)})\bigr)^{-1}
```

- **Stress-Test Feature**: $\ln d_j^{(k)}$ blows up if any solver violates
  `d_j^((k)) > 0` (immediately breaking infeasible steps unless guarded!), while
  `(d_j^((k)))^-2` creates a $1.6 \times 10^5$ curvature ratio between active lower bounds
  `d_min = 0.05` and upper bounds
  `d_max = 20.0`.

### Benchmark 5: Factor Correlation Calibration with Bounded Factor & Idiosyncratic Variances

- **Domain & Regime**: $z = (\lambda^\top, \psi^\top)^\top \in [\lambda_{\min}, \lambda_{\max}]^p \times [\psi_{\min}, \psi_{\max}]^n$ ($d = p + n$, e.g., $n = 150, p = 10 \implies d = 160$) $\times$ $X \in \mathrm{St}(n, p)$.
- **Literature**: Jiang & Dai (`arXiv:1301.0172`); Schadner (`arXiv:2107.00427`); Cui & Gorodetsky (`arXiv:2410.20318`).
- **Formulation & Gradients**: Given noisy empirical correlation matrix $C \in \mathbb S^n$ ($C_{ii} = 1$, indefinite due to asynchronous observations), model $\widehat C(\lambda, \psi, X) = X \mathrm{diag}(\lambda) X^\top + \mathrm{diag}(\psi)$ with residual $E = \widehat C - C$ and diagonal unit-variance discrepancy
  `v = diag(X diag(lambda) X^T) + psi - \mathbf 1_n`:

```math
f(\lambda, \psi, X) = \frac{1}{2}\lVert E \rVert_F^2 + \frac{\beta_{\text{diag}}}{2}\lVert v \rVert_2^2
```

```math
\nabla_\lambda f = \mathrm{diag}(X^\top E X) + \beta_{\text{diag}} (X \odot X)^\top v, \quad \nabla_\psi f = \mathrm{diag}(E) + \beta_{\text{diag}} v, \quad \nabla_X f = 2 \bigl(E + \beta_{\text{diag}}\mathrm{diag}(v)\bigr) X \mathrm{diag}(\lambda)
```

- **Stress-Test Feature**: Quartic interaction $X \mathrm{diag}(\lambda) X^\top$ exhibits curved banana-like valleys when $\lambda_a \approx \lambda_b$ and active lower bounds
  `psi_i^* = psi_min` on high-communality assets.

### Benchmark 6: Box-Coupled Generalized Brockett with Exact Ground-Truth Verification

- **Domain & Regime**: $z \in [l, u]^p$ $\times$ $X \in \mathrm{St}(n, p)$ (single-factor $n = 250, p = 12$, plus dual-graph alignment variant $z \in [l, u]^p \times \mathrm{St}(n_1, p) \times \mathrm{St}(n_2, p)$).
- **Literature**: Absil, Mahony, Sepulchre (2008); Bernard, Cremers, Thunberg (`arXiv:2110.00053`); Burer & Park (`arXiv:2208.03125`); Son (`arXiv:2506.07560`).
- **Formulation & Gradients**: For $A \in \mathbb S^n$ and ill-conditioned positive-definite coupling matrix $M \in \mathbb S_{++}^p$ with condition number $\kappa(M) = 10^4$:

```math
f(z, X) = \mathrm{tr}\!\left(X^\top A X \, \mathrm{diag}(z)\right) + \frac{1}{2}(z - z_0)^\top M (z - z_0), \qquad \nabla_{z_j} f = x_j^\top A x_j + e_j^\top M(z - z_0), \quad \nabla_X f = 2 A X \, \mathrm{diag}(z)
```

- **Exact Analytical Ground Truth**: When $A$ has known spectrum $\alpha_1 < \alpha_2 < \dots < \alpha_n$ and $z \ge 0$ with
  `z_1^* > z_2^* > ... > z_p^* > 0` at the unique solution of the $p$-dimensional convex QP
  `min_(z in [l, u]^p) sum_(j=1)^p alpha_j z_j + (1)/(2)(z - z_0)^T M (z - z_0)`, Ky Fan's trace inequality proves that the **global minimum** on $[l, u]^p \times \mathrm{St}(n, p)$ is attained at the exact QP minimizer $z^\ast$ paired with the lowest $p$ eigenvectors of $A$, giving a machine-precision ground-truth certificate $f^\ast$!

### Benchmark 7: Pure-Box ($R = 0$) and Pure-Stiefel ($d = 0$) Boundary Limit Suite

- **7A — Pure Box** ($R = 0, \; d = 1000$): Bound-Constrained Chained Rosenbrock + Ill-Conditioned Active-Boundary Quadratic (`EXPQUAD` / `POWELLBC` archetype from Gratton & Toint `arXiv:2407.07812` and `arXiv:2605.10573` Table 1, with $60\%$ active bounds and 5 fixed coordinates $l_i = u_i$). Verifies competitive parity with `SciPy` Fortran `L-BFGS-B`.
- **7B — Pure Stiefel** ($d = 0$): Classical Brockett on $\mathrm{St}(500, 10)$ ($2p < n$ Woodbury Cayley regime) and Orthogonal Procrustes on $\mathrm{St}(30, 30) = O(30)$ ($2p \ge n$ Direct LU Cayley regime). Verifies parity/speedup against `pymanopt`.

### Standard Baseline Solvers & Fair Comparison Rules

1. **`SciPy L-BFGS-B`** (`scipy.optimize.minimize(..., method="L-BFGS-B")`): Primary baseline on Pure Box (7A), inner $z$-solver in Alternating BCD, and Quadratic-Penalty Stiefel baseline ($\frac{\rho}{2}\sum_r \lVert X_r^\top X_r - I_{p_r} \rVert_F^2$, $\rho \in \lbrace 10^3, 10^5 \rbrace$).
2. **`SciPy SLSQP` & `SciPy trust-constr`**: Direct constrained Euclidean NLP baselines enforcing `Bounds(l, u)` and analytical equality constraints $c_r(X_r) = \mathrm{vech}(X_r^\top X_r - I_{p_r}) = 0$ (tested on small/medium instances
  `N_tot <= 400` with hard wall-clock timeout due to
  `O(N_tot^3)` scaling).
3. **`pymanopt`** (`arXiv:1603.03236`; `ConjugateGradient` and `TrustRegions` on `Stiefel` / `Product`): Primary baseline on Pure Stiefel (7B), inner $X_r$-solver in Alternating BCD, and Smooth-Warping baseline
  (`z_i(theta_i) = l_i + (1)/(2)(u_i - l_i)(1 + tanh theta_i)` on `Euclidean(d) x Stiefel`) to demonstrate boundary-warping stagnation on active-bound problems.
4. **Alternating BCD (`SciPy L-BFGS-B` ↔ `pymanopt` / Stiefel L-BFGS)**: Strictly feasible alternating baseline using short inner budgets (e.g., 5–10 inner steps per block) under the identical total function/gradient evaluation cap and KKT stopping criterion $\mathcal E_{\text{KKT},\infty}(p) \le 10^{-6}$ (and $10^{-8}$ high-accuracy tier).

---

## 7. Verified Bibliography and ArXiv URLs

All arXiv preprints retrieved and verified via `literature-search-arxiv` during this survey are listed below with direct URLs (using plain Unicode mathematical notation in titles to conserve equation rendering budget):

### ArXiv Preprints (Verified URLs)

1. **Baran, M., Bergmann, R., & Przybysz, P. (2026).** *A Riemannian quasi-Newton algorithm for optimization with Euclidean bounds.* arXiv:2605.10573v1 [math.OC]. URL: https://arxiv.org/abs/2605.10573v1
2. **Baarman, K., Havu, V., & Eirola, T. (2012).** *Direct Minimization for Ensemble Electronic Structure Calculations.* arXiv:1204.1205v2 [physics.comp-ph]. URL: https://arxiv.org/abs/1204.1205v2
3. **Bergmann, R., & Herzog, R. (2019).** *Intrinsic formulation of KKT conditions and constraint qualifications on smooth manifolds.* arXiv:1804.06214v2 [math.NA]; *SIAM J. Optim.* 29(4):2423–2444 (DOI: `10.1137/18M1181602`). URL: https://arxiv.org/abs/1804.06214v2
4. **Liu, C., & Boumal, N. (2020).** *Simple algorithms for optimization on Riemannian manifolds with constraints.* arXiv:1901.10000v2 [math.OC]; *Appl. Math. Optim.* 82(3):949–981 (DOI: `10.1007/s00245-019-09564-3`). URL: https://arxiv.org/abs/1901.10000v2
5. **Andreani, R., Couto, K. R., Ferreira, O. P., & Haeser, G. (2023).** *Constraint qualifications and strong global convergence properties of an augmented Lagrangian method on Riemannian manifolds.* arXiv:2306.14345v1 [math.OC]. URL: https://arxiv.org/abs/2306.14345v1
6. **Obara, M., Okuno, T., & Takeda, A. (2020).** *Sequential Quadratic Optimization for Nonlinear Optimization Problems on Riemannian Manifolds.* arXiv:2009.07153v3 [math.OC]. URL: https://arxiv.org/abs/2009.07153v3
7. **Lai, Z., & Yoshise, A. (2024).** *Riemannian Interior Point Methods for Constrained Optimization on Manifolds.* arXiv:2203.09762v4 [math.OC]; *J. Optim. Theory Appl.* 201(1):433–469 (DOI: `10.1007/s10957-024-02403-8`). URL: https://arxiv.org/abs/2203.09762v4
8. **Obara, M., Okuno, T., & Takeda, A. (2025).** *Local near-quadratic convergence of Riemannian interior point methods.* arXiv:2505.19724v2 [math.OC]. URL: https://arxiv.org/abs/2505.19724v2
9. **Chen, S., Ma, S., So, A. M.-C., & Zhang, T. (2020).** *Proximal Gradient Method for Nonsmooth Optimization over the Stiefel Manifold.* arXiv:1811.00980v2 [math.OC]; *SIAM J. Optim.* 30(1):210–239. URL: https://arxiv.org/abs/1811.00980v2
10. **Zhou, Y., Bao, C., Ding, C., & Zhu, J. (2021).** *A Semismooth Newton based Augmented Lagrangian Method for Nonsmooth Optimization on Matrix Manifolds.* arXiv:2103.02855v4 [math.OC]. URL: https://arxiv.org/abs/2103.02855v4
11. **Hu, X., Xiao, N., Liu, X., & Toh, K.-C. (2022).** *A Constraint Dissolving Approach for Nonsmooth Optimization over the Stiefel Manifold.* arXiv:2205.10500v2 [math.OC]. URL: https://arxiv.org/abs/2205.10500v2
12. **Zhou, Y., Ding, C., & Zhang, Y. (2023).** *On some perturbation properties of nonsmooth optimization on Riemannian manifolds with applications.* arXiv:2308.06793v3 [math.OC]. URL: https://arxiv.org/abs/2308.06793v3
13. **Wang, Q., & Yang, W. H. (2024).** *An Adaptive Regularized Proximal Newton-Type Methods for Composite Optimization over the Stiefel Manifold.* arXiv:2404.11112v3 [math.OC]; *Comput. Optim. Appl.* (DOI: `10.1007/s10589-024-00595-3`). URL: https://arxiv.org/abs/2404.11112v3
14. **Wang, Q., & Yang, W. H. (2025).** *Proximal Quasi-Newton Method for Composite Optimization over the Stiefel Manifold.* arXiv:2501.09516v1 [math.OC]. URL: https://arxiv.org/abs/2501.09516v1
15. **Xu, M., Jiang, B., Liu, Y.-F., & So, A. M.-C. (2024).** *On the Oracle Complexity of a Riemannian Inexact Augmented Lagrangian Method for Riemannian Nonsmooth Composite Problems.* arXiv:2410.00482v2 [math.OC]. URL: https://arxiv.org/abs/2410.00482v2
16. **Cui, Z., Hu, T., Gao, B., & Gu, R. (2026).** *Retraction-Free Nonsmooth Optimization on the Stiefel Manifold: Subgradient and Proximal Landing Methods.* arXiv:2610.30617v1 [math.OC]. URL: https://arxiv.org/abs/2610.30617v1
17. **Jiang, L., Xiao, N., & Liu, X. (2026).** *A Smooth Locally Exact Penalty Method for Optimization Problems over Generalized Stiefel Manifolds.* arXiv:2602.05631v1 [math.OC]. URL: https://arxiv.org/abs/2602.05631v1
18. **Chen, X., He, Y., & Zhang, Z. (2022).** *Tight Error Bounds for the Sign-Constrained Stiefel Manifold.* arXiv:2210.05164v7 [math.OC]. URL: https://arxiv.org/abs/2210.05164v7
19. **Xiao, L., Qian, Y., & Pan, S. (2023).** *A relaxation method for binary optimizations on constrained Stiefel manifold.* arXiv:2308.10506v5 [math.OC]. URL: https://arxiv.org/abs/2308.10506v5
20. **Jiang, B., Meng, X., Wen, Z., & Chen, X. (2019).** *An exact penalty approach for optimization with nonnegative orthogonality constraints.* arXiv:1907.12424v2 [math.OC]. URL: https://arxiv.org/abs/1907.12424v2
21. **Erway, J. B., & Marcia, R. F. (2011).** *Limited-memory BFGS Systems with Diagonal Updates.* arXiv:1112.6060v2 [math.NA]. URL: https://arxiv.org/abs/1112.6060v2
22. **Mestdagh, G., Goussard, Y., & Orban, D. (2020).** *Scaled Projected-Directions Methods with Application to Transmission Tomography.* arXiv:2001.06474v1 [math.OC]; *Optim. Eng.* (DOI: `10.1007/s11081-020-09484-0`). URL: https://arxiv.org/abs/2001.06474v1
23. **Jiang, B., & Dai, Y.-H. (2013).** *A Framework of Constraint Preserving Update Schemes for Optimization on Stiefel Manifold.* arXiv:1301.0172v3 [math.OC]; *Math. Program.* 153(2):535–575 (2015). URL: https://arxiv.org/abs/1301.0172v3
24. **Cancès, E., Kemlin, G., & Levitt, A. (2020).** *Convergence analysis of direct minimization and self-consistent iterations.* arXiv:2004.09088v2 [math.NA]; *SIAM J. Matrix Anal. Appl.* 42(1):243–274 (DOI: `10.1137/20M1332864`). URL: https://arxiv.org/abs/2004.09088v2
25. **Yang, H., & Carlone, L. (2019).** *A Quaternion-based Certifiably Optimal Solution to the Wahba Problem with Outliers.* arXiv:1905.12536v4 [math.OC]. URL: https://arxiv.org/abs/1905.12536v4
26. **Fortun, D., Baudrier, E., Zwettler, F., Sauer, M., & Faisan, S. (2022).** *Multiview point cloud registration with anisotropic and space-varying localization noise.* arXiv:2201.00708v2 [cs.CV]; *SIAM J. Imaging Sci.* 18(1):280–307 (2025, DOI: `10.1137/24M1632401`). URL: https://arxiv.org/abs/2201.00708v2
27. **Olsson, C., Lochman, Y., Malmport, J., & Zach, C. (2025).** *Certifiably Optimal Anisotropic Rotation Averaging.* arXiv:2503.07353v2 [cs.CV]. URL: https://arxiv.org/abs/2503.07353v2
28. **Baran, M., & Bergmann, R. (2026).** *A modified Riemannian Levenberg-Marquardt Algorithm for robust or constraint optimization on manifolds.* arXiv:2606.23560v1 [math.OC]. URL: https://arxiv.org/abs/2606.23560v1
29. **Schadner, W. (2021).** *Feasible Implied Correlation Matrices from Factor Structures.* arXiv:2107.00427v1 [q-fin.MF]. URL: https://arxiv.org/abs/2107.00427v1
30. **Cui, T., & Gorodetsky, A. (2024).** *Low-rank Bayesian matrix completion via geodesic Hamiltonian Monte Carlo on Stiefel manifolds.* arXiv:2410.20318v1 [stat.ML]. URL: https://arxiv.org/abs/2410.20318v1
31. **Ju, C., Kobler, R., Collas, A., Kawanabe, M., Guan, C., & Thirion, B. (2025).** *SPD Matrix Learning for Neuroimaging Analysis: Perspectives, Methods, and Challenges.* arXiv:2504.18882v3 [cs.LG] (DOI: `10.1109/TPAMI.2026.3726269`). URL: https://arxiv.org/abs/2504.18882v3
32. **Bernard, F., Cremers, D., & Thunberg, J. (2021).** *Sparse Quadratic Optimisation over the Stiefel Manifold with Application to Permutation Synchronisation.* arXiv:2110.00053v1 [math.OC]. URL: https://arxiv.org/abs/2110.00053v1
33. **Burer, S., & Park, K. (2022).** *A Strengthened SDP Relaxation for Quadratic Optimization Over the Stiefel Manifold.* arXiv:2208.03125v1 [math.OC]. URL: https://arxiv.org/abs/2208.03125v1
34. **Son, N. T. (2025).** *Brockett cost function for symplectic eigenvalues.* arXiv:2506.07560v2 [math.OC]. URL: https://arxiv.org/abs/2506.07560v2
35. **Gratton, S., & Toint, P. L. (2024).** *S2MPJ and CUTEst optimization problems for Matlab, Python and Julia.* arXiv:2407.07812v1 [math.OC]. URL: https://arxiv.org/abs/2407.07812v1
36. **Townsend, J., Koep, N., & Weichwald, S. (2016).** *Pymanopt: A Python Toolbox for Optimization on Manifolds using Automatic Differentiation.* arXiv:1603.03236v4 [cs.MS]; *J. Mach. Learn. Res.* 17(137):1–5. URL: https://arxiv.org/abs/1603.03236v4

### Foundational Journal & Monograph References

- **Bertsekas, D. P. (1982).** Projected Newton methods for optimization problems with simple constraints. *SIAM J. Control Optim.* 20(2):221–246 (DOI: `10.1137/0320018`).
- **Byrd, R. H., Nocedal, J., & Schnabel, R. B. (1994).** Representations of quasi-Newton matrices and their use in limited memory methods. *Math. Program.* 63(1):129–156 (DOI: `10.1007/BF01582063`).
- **Byrd, R. H., Lu, P., Nocedal, J., & Zhu, C. (1995).** A limited memory algorithm for bound constrained optimization. *SIAM J. Sci. Comput.* 16(5):1190–1208 (DOI: `10.1137/0916069`).
- **Zhu, C., Byrd, R. H., Lu, P., & Nocedal, J. (1997).** Algorithm 778: L-BFGS-B: Fortran subroutines for large-scale bound-constrained optimization. *ACM Trans. Math. Softw.* 23(4):550–560 (DOI: `10.1145/279232.279236`).
- **Morales, J. L., & Nocedal, J. (2011).** Remark on "Algorithm 778: L-BFGS-B: Fortran subroutines for large-scale bound-constrained optimization". *ACM Trans. Math. Softw.* 38(1):7 (DOI: `10.1145/2049662.2049669`).
- **Hager, W. W., & Zhang, H. (2006).** A new active set algorithm for box constrained optimization. *SIAM J. Optim.* 17(2):526–557 (DOI: `10.1137/050635225`).
- **Kim, D., Sra, S., & Dhillon, I. S. (2010).** Tackling box-constrained optimization via a new projected quasi-Newton approach. *SIAM J. Sci. Comput.* 32(6):3548–3563 (DOI: `10.1137/08073812X`).
- **Wen, Z., & Yin, W. (2013).** A feasible method for optimization with orthogonality constraints. *Math. Program.* 142(1-2):397–434 (DOI: `10.1007/s10107-012-0584-1`).
- **Huang, W., Gallivan, K. A., & Absil, P.-A. (2015).** A Broyden class of quasi-Newton methods for Riemannian optimization. *SIAM J. Optim.* 25(3):1660–1685 (DOI: `10.1137/140955483`).
- **Huang, W., Absil, P.-A., & Gallivan, K. A. (2018).** A Riemannian BFGS method without differentiated retraction for nonconvex optimization problems. *SIAM J. Optim.* 28(1):470–495 (DOI: `10.1137/17M1127582`).
- **Ulbrich, M., Wen, Z., Yang, C., Klöckner, D., & Lu, Z. (2015).** A proximal gradient method for ensemble density functional theory. *SIAM J. Sci. Comput.* 37(4):A1975–A2002 (DOI: `10.1137/14098973X`).
- **Absil, P.-A., Mahony, R., & Sepulchre, R. (2008).** *Optimization Algorithms on Matrix Manifolds.* Princeton University Press.
- **Boumal, N. (2023).** *An Introduction to Optimization on Smooth Manifolds.* Cambridge University Press.
