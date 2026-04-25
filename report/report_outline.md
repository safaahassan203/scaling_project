# Regime Uncertainty in AI Scaling Laws
## Draft Report Outline

### 1. Introduction and Motivation

Start from the motivating public question: will continued increases in training compute keep producing predictable performance gains? Frame Aschenbrenner-style projections as one reason this question matters, but keep the paper mathematical rather than polemical.

Working thesis:

> The important question is not simply whether scaling laws "hold" or "break." A more decision-relevant question is whether current evidence identifies the scaling regime well enough to justify frontier-scale extrapolation.

Main contribution:

- Fit or calibrate scaling-law models.
- Show how exponent uncertainty propagates into frontier-scale forecasts.
- Derive bottleneck thresholds under finite high-quality data and repeated-token decay.
- Quantify, with a toy dynamic-programming model, when it is worth spending compute to learn the scaling regime before committing to a frontier run.

### 2. Variables and Assumptions

Core variables:

| Symbol | Meaning |
|---|---|
| \(N\) | Number of model parameters |
| \(D\) | Total processed training tokens |
| \(U\) | Unique high-quality training tokens |
| \(U_{\max}\) | Available unique high-quality token budget |
| \(e\) | Number of epochs, \(e = D/U\) |
| \(F\) | Training compute in FLOP, approximated by \(F \approx 6ND\) |
| \(L\) | Cross-entropy loss or loss proxy |
| \(\alpha,\beta\) | Parameter and data scaling exponents |
| \(R_D^*\) | Repetition scale controlling decay in repeated-token value |
| \(B\) | Total lab compute budget in the sequential decision model |
| \(p_t(\theta)\) | Current belief over uncertain scaling parameters |

Key assumptions to defend:

- Public scaling laws are locally useful but not guaranteed far outside the observed range.
- Loss is an imperfect but mathematically tractable proxy for model performance.
- High-quality unique data is finite.
- Repeated data has diminishing marginal value.
- Small experiments provide noisy but useful information about scaling parameters.

### 3. Layer 1: Statistical Scaling Model

Baseline model:

\[
L(N,D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}.
\]

Initial calibration can use Hoffmann et al.'s parametric fit:

\[
E=1.69,\quad A=406.4,\quad B=410.7,\quad \alpha=0.34,\quad \beta=0.28.
\]

Methods:

- Nonlinear least squares if enough public data is collected.
- Otherwise use literature parameters and scenario uncertainty.
- Bootstrap or Monte Carlo parameter perturbations.
- Plot projected loss uncertainty at \(10^{22}\)-\(10^{29}\) FLOP.

AM115 connection:

- Statistical modeling.
- Least squares / maximum likelihood.
- Assumption checking.
- Parameter uncertainty and extrapolation risk.

Expected figure:

- Loss projection bands as compute increases.

### 4. Layer 2: Constrained Optimization with Data Bottlenecks

Unconstrained compute allocation:

\[
\min_{N,D} L(N,D)
\quad \text{subject to} \quad 6ND = F.
\]

Analytic solution:

\[
N^*(F)
=
\left[
\frac{\alpha A}{\beta B}
\left(\frac{F}{6}\right)^\beta
\right]^{1/(\alpha+\beta)},
\quad
D^*(F) = \frac{F}{6N^*(F)}.
\]

Data-constrained extension:

\[
U \leq U_{\max}, \quad D=eU.
\]

Repeated-token effective data:

\[
D_{\text{eff}}
=
U\left[1 + R_D^*\left(1-e^{-(e-1)/R_D^*}\right)\right].
\]

Then optimize:

\[
L(N,D_{\text{eff}})
\quad \text{subject to} \quad
6ND=F,\quad U \leq U_{\max}.
\]

Main output:

- A regime diagram showing data-rich Chinchilla scaling versus data-constrained repeated-token scaling.
- Critical thresholds \(F^*(U_{\max})\) where unconstrained optimal data demand reaches the data cap.
- Empirical repeated-data penalty curves from the datablations validation-loss data.

Current empirical anchor:

- Matched datablations runs compare the same model size and same processed-token budget while varying unique tokens / epochs.
- In the current processed table, the median validation-loss increase relative to a one-epoch control is about \(0.016\), or \(0.63\%\), up to 4 epochs.
- Above 4 epochs the median penalty is larger, about \(0.069\), or \(2.66\%\).
- At 10+ epochs the median penalty is much larger, about \(0.496\), or \(20.13\%\).

Interpretation:

The evidence does not say that repetition immediately breaks scaling. It suggests a softer bottleneck: small amounts of repetition are nearly benign in these runs, while heavy repetition creates a sharp degradation regime.

AM115 connection:

- Constrained optimization.
- Lagrange multipliers.
- Sensitivity analysis.

### 5. Layer 3: Sequential Decision / Optimal Control

Model a lab with total compute budget \(B\). It can either:

- immediately spend compute on a large run using current scaling estimates;
- spend a small amount of compute on an experiment that reveals information about the scaling regime;
- adapt its final training allocation after observing the experiment.

State:

\[
s_t = (b_t, p_t(\theta)),
\]

where \(b_t\) is remaining compute and \(p_t(\theta)\) is uncertainty over scaling parameters.

Toy version:

- \(\theta\) has two possible states: repeated data has low value or high value.
- A probe experiment gives a noisy signal about \(\theta\).
- After the signal, the lab updates its belief and chooses a final allocation.

Value of information:

\[
\text{VOI}
=
\mathbb{E}[L_{\text{open-loop}}]
-
\mathbb{E}[L_{\text{closed-loop}}].
\]

Expected conclusion:

- Far from regime boundaries, VOI is small.
- Near data/repetition bottlenecks, VOI can become positive and large enough to justify intermediate experiments.

AM115 connection:

- Dynamic programming.
- Closed-loop versus open-loop policies.
- Value of information.
- Stochastic optimal control.

### 6. Sensitivity Analysis

Statistical sensitivity:

- Vary \(\alpha,\beta\).
- Vary coefficient uncertainty.
- Compare Chinchilla-style and compute-only forms.

Bottleneck sensitivity:

- Vary \(U_{\max}\) across \(10^{13}\)-\(10^{14}\) tokens.
- Vary \(R_D^*\), the repeated-data decay scale.
- Compare regime boundaries under different repeated-token functions.

Decision sensitivity:

- Vary probe cost.
- Vary probe accuracy.
- Vary prior probability of each scaling regime.
- Vary total compute budget.

### 7. Strengths and Weaknesses

Strengths:

- Makes hidden scaling assumptions explicit.
- Produces concrete thresholds and policy comparisons.
- Uses class methods naturally.
- Addresses a live question without overclaiming.

Weaknesses:

- Public model data is incomplete.
- Loss is not the same as broad capability.
- Small experiments may not transfer perfectly to frontier scale.
- The optimal-control layer is initially a toy model.
- Repetition and data quality are compressed into a small number of parameters.

### 8. Conclusion

The report should end with a careful claim:

> Scaling laws can remain locally valid while frontier projections become decision-unstable. The central issue is regime uncertainty: near data and repeated-token bottlenecks, small changes in assumptions can change the optimal use of compute. In those regions, adaptive experimentation may be more valuable than immediate scale-up.

### Immediate Next Tasks

1. Verify the first-pass code outputs and refine the figures.
2. Build a small cleaned source table from Chinchilla, data-constrained scaling, and public model reports.
3. Decide whether the final report will fit parameters from data or use literature calibration plus scenario uncertainty.
4. Expand the dynamic-programming toy model into a clearer finite-stage formulation if time permits.
