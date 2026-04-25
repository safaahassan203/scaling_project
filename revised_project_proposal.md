# Final Project Proposal - APMTH 115
## Regime Uncertainty in AI Scaling Laws: Compute Allocation, Data Bottlenecks, and the Value of Information

**Author:** Safaa Hassan  
**Date:** April 2026

---

## 1. Motivation

Empirical scaling laws have become one of the main tools used to reason about future AI progress. A common story is that if training compute, model size, and data continue to scale, then model performance should continue improving in a predictable way. This view appears in technical scaling-law work, industry discussions, and broader arguments about near-term transformative AI, including Leopold Aschenbrenner's *Situational Awareness*.

But scaling-law extrapolation is fragile in a way that is easy to understate. The question is not only whether a fitted power law has wide error bars. The deeper issue is that a small change in assumptions can move a lab into a different training regime: from data-rich Chinchilla-style scaling, to data-constrained repeated-token scaling, to a regime where extra compute has sharply diminishing returns. In those boundary regions, the correct decision may be not simply "train the biggest model possible," but to spend some compute on intermediate experiments that reduce uncertainty before committing frontier-scale resources.

This project studies the following question:

> When do AI scaling-law projections become regime-uncertain, and how should compute be allocated when a lab is uncertain about scaling exponents, data limits, and repeated-data efficiency?

The goal is not to prove that scaling laws will or will not hold indefinitely. Instead, the project builds a mathematical framework for identifying when extrapolations are stable, when they are sensitive to bottleneck assumptions, and when adaptive experimentation has high value.

---

## 2. Main Research Questions

1. How much uncertainty in fitted scaling-law parameters is amplified when projecting to frontier-scale compute budgets?
2. Under finite high-quality data, when does the compute-optimal allocation change qualitatively from standard Chinchilla scaling?
3. If a lab is uncertain about the scaling regime, when is it better to spend compute on smaller experiments before training a frontier model?
4. How large is the value of closed-loop, adaptive decision-making compared with an open-loop extrapolation policy?

---

## 3. Model Design

The project has three connected layers, each corresponding to a modeling method from AM 115: statistical modeling, constrained optimization, and dynamic programming / optimal control.

---

### Layer 1: Statistical Scaling Model

**Method:** statistical modeling, nonlinear regression, bootstrap / Monte Carlo uncertainty propagation, goodness-of-fit checks.

The baseline model is the Chinchilla-style loss function:

$$
L(N,D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta},
$$

where:

| Variable | Definition |
|---|---|
| $L$ | Cross-entropy loss or benchmark-derived loss proxy |
| $N$ | Number of model parameters |
| $D$ | Number of training tokens |
| $F$ | Training compute, approximated by $F \approx 6ND$ |
| $A,B,E$ | Scaling-law constants |
| $\alpha,\beta$ | Scaling exponents for parameters and data |
| $\theta$ | Vector of fitted scaling parameters |

The fitted model will be used to project performance at compute budgets such as $10^{25}$ to $10^{28}$ FLOP. Uncertainty in $\theta$ will be propagated with bootstrap or Monte Carlo sampling to estimate the range of projected losses and optimal allocations.

This layer will also compare alternative specifications, such as:

$$
L(F) = E + C F^{-\gamma}
$$

and data-constrained variants where repeated tokens have less value than unique tokens.

**Purpose:** identify where ordinary extrapolation is statistically stable and where small exponent changes lead to large changes in predicted returns.

---

### Layer 2: Constrained Optimization with Data Bottlenecks

**Method:** constrained optimization, Lagrange multipliers, sensitivity analysis.

Given a fixed compute budget $F$, the standard compute-allocation problem is:

$$
\min_{N,D} L(N,D)
\quad \text{subject to} \quad 6ND = F.
$$

This recovers the usual compute-optimal allocation between model size and training data.

To model bottlenecks, introduce a finite pool of high-quality unique data:

$$
U \leq U_{\max},
$$

where $U$ is the number of unique high-quality tokens and $U_{\max}$ is the maximum available supply. Total training tokens may exceed $U$ through repetition:

$$
D = eU,
$$

where $e$ is the number of epochs. Repeated data is modeled through an effective-token function:

$$
D_{\text{eff}} = U \cdot g(e),
$$

with $g(1)=1$, $g'(e)>0$, and diminishing returns $g''(e)<0$. A simple family is:

$$
g(e) = 1 + \eta \log(e),
$$

or

$$
g(e) = e^\eta, \quad 0 < \eta \leq 1,
$$

where $\eta$ measures repeated-token efficiency.

The constrained problem becomes:

$$
\min_{N,U,e} \ E + \frac{A}{N^\alpha} + \frac{B}{(U g(e))^\beta}
$$

subject to:

$$
6N(eU) = F, \quad U \leq U_{\max}, \quad e \geq 1.
$$

| Variable | Definition |
|---|---|
| $U$ | Unique high-quality tokens |
| $U_{\max}$ | Maximum available high-quality tokens |
| $e$ | Number of epochs / repetitions |
| $D_{\text{eff}}$ | Effective data after repetition discount |
| $\eta$ | Efficiency of repeated tokens |
| $F^*$ | Critical compute where the data constraint begins to bind |

The main output of this layer is a **regime diagram** showing which allocation policy is optimal for different values of $F$, $U_{\max}$, $\alpha$, $\beta$, and $\eta$.

**Purpose:** show that scaling projections can be qualitatively unstable near bottleneck boundaries. The issue is not only wider error bars; the optimal training strategy itself can change.

---

### Layer 3: Sequential Decision Model / Optimal Control

**Method:** dynamic programming, stochastic optimal control, value of information.

A lab has a total compute budget $B$ over several stages. At each stage, it chooses whether to:

- run a small or medium experiment to learn about scaling parameters;
- train a larger model using the current best estimate of the scaling law;
- save compute for a final frontier run.

The state at stage $t$ is:

$$
s_t = (b_t, p_t(\theta)),
$$

where $b_t$ is remaining compute and $p_t(\theta)$ is the current posterior or uncertainty distribution over scaling parameters such as $\alpha,\beta,\eta$.

An action $a_t$ specifies an experiment:

$$
a_t = (N_t, U_t, e_t),
$$

with compute cost:

$$
c(a_t) = 6N_t(e_t U_t).
$$

After taking action $a_t$, the lab observes a noisy loss:

$$
Y_t = L(N_t, U_t, e_t; \theta) + \epsilon_t.
$$

The observation updates uncertainty about $\theta$. The objective is to minimize expected final loss or expected regret:

$$
\min_\pi \mathbb{E}_\pi[L_{\text{final}}],
$$

where $\pi$ is a policy mapping states to actions.

The project will compare:

| Policy | Description |
|---|---|
| Open-loop policy | Choose all experiments in advance using current scaling estimates |
| Greedy frontier policy | Spend most compute immediately on the largest model predicted to be optimal |
| Closed-loop adaptive policy | Run experiments, update parameter uncertainty, then choose later actions |

The value of information is:

$$
\text{VOI} =
\mathbb{E}[L_{\text{open-loop}}]
-
\mathbb{E}[L_{\text{closed-loop}}].
$$

**Purpose:** quantify when intermediate experiments are worth their compute cost. The expected result is that VOI is small far from regime boundaries, but large near data-bottleneck or repeated-data-efficiency thresholds.

---

## 4. Key Assumptions

| Assumption | Rationale | Sensitivity Test |
|---|---|---|
| Chinchilla-style power laws approximate current pretraining loss | Standard empirical baseline in the scaling-law literature | Compare to compute-only and data-constrained variants |
| Training compute satisfies $F \approx 6ND$ | Common approximation for dense transformer training | Vary constant factor and check whether regime boundaries move qualitatively |
| High-quality unique data is finite | Motivated by data exhaustion estimates and data-constrained scaling work | Vary $U_{\max}$ across orders of magnitude |
| Repeated tokens have diminishing marginal value | Supported by data-constrained scaling experiments | Vary repeated-token efficiency $\eta$ |
| Small experiments reveal information about frontier scaling | Necessary for sequential decision model | Vary noise level and transferability of small-run estimates |
| Benchmark performance can be treated as a noisy proxy for capability | Public loss data is limited | Compare loss-based and benchmark-based fits separately |

---

## 5. Sensitivity Analysis

Sensitivity analysis is central to the project rather than an afterthought.

**Layer 1: statistical sensitivity**

- Bootstrap data points and refit scaling exponents.
- Vary $\alpha,\beta,\eta$ across plausible confidence intervals.
- Compare residuals across model families and scaling-law specifications.
- Measure how uncertainty grows from observed-scale compute to frontier-scale compute.

**Layer 2: bottleneck sensitivity**

- Vary $U_{\max}$ across low, medium, and high data-availability scenarios.
- Vary repeated-token efficiency $\eta$.
- Compute the critical surface separating data-rich and data-constrained regimes.
- Test whether the same qualitative regime diagram appears under different functional forms for $g(e)$.

**Layer 3: decision sensitivity**

- Vary total lab compute budget $B$.
- Vary the noise level of small experiments.
- Vary the number of decision stages.
- Compare open-loop and closed-loop policies near and far from regime boundaries.

---

## 6. Expected Findings

The project is designed to test the following claims:

1. Scaling-law extrapolations can be statistically uncertain even before considering physical or data constraints.
2. Data constraints create regime uncertainty: small changes in assumptions about usable data or repeated-token value can change the optimal allocation of compute.
3. Near regime boundaries, adaptive experimentation can outperform fixed extrapolation policies.
4. The value of information is highest precisely where public debates about future AI progress are most sensitive: large compute budgets, uncertain data limits, and uncertain returns to repetition.

The main conclusion will be framed carefully:

> The question is not simply whether scaling laws hold or break. A more decision-relevant question is whether the current evidence identifies the scaling regime well enough to justify frontier-scale extrapolation. When regime uncertainty is high, compute spent on learning the scaling law can be more valuable than compute spent immediately on scaling up.

---

## 7. Data Sources

| Source | Use |
|---|---|
| Hoffmann et al. (2022), Chinchilla | Baseline compute-optimal scaling law |
| Kaplan et al. (2020), Scaling Laws | Earlier scaling-law comparison |
| Muennighoff et al. (2023/2025), Data-Constrained LMs | Repeated-data efficiency and data-constrained behavior |
| Epoch AI model database | Public estimates of model size, dataset size, and training compute |
| Public Llama / Mistral / Gemma / OLMo reports | Additional public model-scale and loss/benchmark data |
| MMLU / BIG-Bench / benchmark reports | Optional proxy for capability if loss data is unavailable |

---

## 8. Strengths and Weaknesses

**Strengths**

- Directly addresses a live and important question: whether more compute will continue producing predictable gains.
- Connects public scaling debates to explicit mathematical assumptions.
- Uses course methods naturally: statistical modeling, constrained optimization, dynamic programming, and sensitivity analysis.
- Produces concrete outputs: uncertainty bands, bottleneck regime diagrams, and open-loop vs closed-loop policy comparisons.
- Avoids overclaiming by focusing on decision instability rather than claiming to prove the future of AI progress.

**Weaknesses**

- Public frontier-model data is incomplete and sometimes noisy.
- Cross-entropy loss and benchmark performance are imperfect proxies for real-world capability.
- Small-scale experiments may not perfectly predict frontier-scale behavior.
- The repeated-token efficiency function $g(e)$ is a simplification.
- The dynamic programming layer will likely require a simplified discretized state space to stay feasible for a class project.

---

## 9. Deliverables

1. A fitted baseline scaling model with parameter uncertainty.
2. A comparison of projected losses under multiple scaling-law assumptions.
3. A constrained optimization derivation for data-rich and data-constrained regimes.
4. A regime diagram showing where compute, data, and repetition assumptions change the optimal policy.
5. A toy dynamic-programming model comparing open-loop and closed-loop compute allocation.
6. A final discussion connecting the mathematical results to the broader question of whether continued scaling should be expected to yield continued gains.

---

## 10. Proposed Timeline

| Week | Task |
|---|---|
| Week 1 | Build dataset, fit baseline scaling models, quantify uncertainty |
| Week 2 | Derive and implement constrained optimization with finite data and repeated-token efficiency |
| Week 3 | Build simplified sequential decision model and compare policies |
| Week 4 | Run sensitivity analysis, create figures, write final report |

---

## References

- Hoffmann et al. (2022). *Training Compute-Optimal Large Language Models.*
- Kaplan et al. (2020). *Scaling Laws for Neural Language Models.*
- Muennighoff et al. (2023). *Scaling Data-Constrained Language Models.*
- Epoch AI. *Data on AI Models.*
- Aschenbrenner (2024). *Situational Awareness.*
- Meng (2018). *Statistical Paradises and Paradoxes in Big Data.*
