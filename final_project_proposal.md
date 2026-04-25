# Final Project Proposal — APMTH 115
## "When Do Scaling Laws Break? A Mathematical Framework for AI Compute Projections and Bottleneck Analysis"

**Author:** Safaa Hassan
**Date:** April 2026

---

## 1. Motivation

Large language model (LLM) performance has followed remarkably consistent empirical scaling laws — loss decreases predictably as a power law of compute, model size, and dataset size (Kaplan et al. 2020; Hoffmann et al. 2022). Recent discourse, including Leopold Aschenbrenner's *Situational Awareness* and Anthropic/OpenAI technical reports, extrapolates these curves forward to predict transformative AI capabilities within years.

However, these extrapolations treat scaling laws as empirical black boxes with no mechanistic justification for why they should continue to hold. This project builds the **first mathematical modeling treatment of AI scaling law breakdown** — asking not just "will scaling laws hold?" but deriving, from first principles, *when* specific physical and data constraints become binding, and what the mathematical signature of saturation looks like.

This connects directly to three central questions in the AI field right now:
- How much does uncertainty in scaling exponents compound at frontier compute scales?
- What happens to optimal compute allocation when high-quality training data is exhausted?
- Is there a principled mathematical model of capability saturation?

---

## 2. Model Design

The project is structured as three interlocking mathematical layers, each using distinct methods from AM 115.

---

### Layer 1: Statistical Regression — Fitting and Extrapolating Scaling Laws

**Method:** Statistical modeling, regression, Monte Carlo uncertainty propagation

**Model:** The Chinchilla scaling law form (Hoffmann et al. 2022):

$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

where:
- $L$ = cross-entropy loss (proxy for capability)
- $N$ = number of model parameters
- $D$ = number of training tokens
- $E, A, B, \alpha, \beta$ = fitted constants

**Approach:**
1. Collect publicly available (loss, N, D, compute) data points from Chinchilla, Llama 1/2/3, and other published scaling studies
2. Fit the model via nonlinear least squares regression to estimate $\alpha, \beta, A, B, E$
3. Use Monte Carlo sampling over parameter uncertainty to generate **confidence intervals on extrapolated loss** at frontier compute scales ($10^{26}$–$10^{28}$ FLOP)
4. Quantify how rapidly uncertainty grows with extrapolation distance

**Key variable list:**
| Variable | Definition |
|---|---|
| $N$ | Number of model parameters |
| $D$ | Number of training tokens |
| $F$ | Total compute (FLOPs), $F \approx 6ND$ |
| $L$ | Cross-entropy loss |
| $\alpha, \beta$ | Scaling exponents (parameters) |
| $A, B, E$ | Fitted scaling constants |
| $\sigma_\alpha, \sigma_\beta$ | Parameter uncertainties |

**Key non-obvious finding:** Small uncertainties in $\alpha$ and $\beta$ compound into order-of-magnitude differences in projected loss at AGI-scale compute — standard extrapolations are far less reliable than they appear.

---

### Layer 2: Constrained Optimization — Bottleneck Analysis and Phase Transitions

**Method:** Constrained optimization (Lagrange multipliers), sensitivity analysis

**Model:** Given a fixed compute budget $F$, minimize loss subject to constraints:

$$\min_{N, D} \ L(N, D) \quad \text{subject to} \quad 6ND = F$$

Solving via Lagrange multipliers recovers the Chinchilla optimal allocation ($N^*, D^*$) from first principles.

**Extension — Data Exhaustion Constraint:**

Introduce a second constraint: finite high-quality training data $D \leq D_{\max}$. Solve the doubly-constrained problem:

$$\min_{N, D} \ L(N, D) \quad \text{subject to} \quad 6ND = F, \quad D \leq D_{\max}$$

**Key variable list:**
| Variable | Definition |
|---|---|
| $F$ | Fixed compute budget (FLOPs) |
| $D_{\max}$ | Maximum available high-quality tokens |
| $N^*, D^*$ | Optimal model size and dataset size |
| $\lambda_1, \lambda_2$ | Lagrange multipliers for each constraint |
| $F^*$ | Critical compute at which data constraint becomes binding |

**Key non-obvious finding:** There exists a **critical compute threshold $F^*$** below which the standard Chinchilla optimum applies, and above which the data constraint forces a qualitatively different allocation regime. This is a phase transition entirely missed by standard scaling law extrapolations.

---

### Layer 3: Diffusion with Saturation — Modeling Capability Ceilings

**Method:** Diffusion equation (PDE), boundary conditions, finite differences

**Model:** Define normalized capability:

$$C(\tau) = 1 - \frac{L(\tau)}{L_0}$$

where $L_0$ is initial (pre-training) loss and $C \in [0, 1]$.

Model $C$ evolving over "effective compute time" $\tau$ as a diffusion process approaching a theoretical ceiling:

$$\frac{\partial C}{\partial \tau} = D \frac{\partial^2 C}{\partial x^2}$$

with:
- **Initial condition:** $C(x, 0) = C_0(x)$ (current capability profile across task difficulty $x$)
- **Absorbing boundary:** $C = 1$ at $x = x_{\text{ceiling}}$ (Bayes-optimal / theoretical performance limit)
- **No-flux boundary:** $\partial C / \partial x = 0$ at $x = 0$ (hardest tasks)

Solve numerically via finite differences. The characteristic timescale for the diffusion front to reach the ceiling gives a model-derived estimate of when scaling returns genuinely saturate.

**Key variable list:**
| Variable | Definition |
|---|---|
| $C(x, \tau)$ | Capability density across task difficulty $x$ at compute time $\tau$ |
| $D$ | Diffusivity (rate of capability spread per unit compute) |
| $x$ | Task difficulty (spatial dimension) |
| $\tau$ | Effective compute time |
| $x_{\text{ceiling}}$ | Location of theoretical performance ceiling |
| $\tau^*$ | Characteristic saturation timescale |

**Extension:** Allow $D = D(\tau)$ to model the effect of architectural improvements (a sudden jump in $D$ at some $\tau$ corresponds to a breakthrough like a new training paradigm).

---

## 3. Assumptions and Justifications

| Assumption | Justification | Sensitivity |
|---|---|---|
| Chinchilla power law form holds in current regime | Validated across many model families in literature | High — test alternative functional forms |
| $F \approx 6ND$ compute approximation | Standard in literature (Kaplan et al.) | Low — constant factor doesn't change qualitative results |
| $D_{\max}$ finite (data exhaustion) | Epoch AI estimates ~$10^{13}$–$10^{14}$ tokens of quality web data | High — vary $D_{\max}$ by ±50% |
| Diffusivity $D$ constant (baseline model) | Simplifying assumption; relaxed in extensions | Medium — vary to model architectural jumps |
| Theoretical ceiling exists and is finite | Any computable task has a Bayes-optimal error rate | Medium — ceiling location is a free parameter |

---

## 4. Sensitivity Analysis

Sensitivity is analyzed across all three layers:

**Layer 1:**
- Vary $\alpha$ and $\beta$ by ±5%, ±10%, ±20% — show compounding effect on projected loss at $10^{27}$ FLOP
- Compare model fits across different subsets of training data (robustness check)

**Layer 2:**
- Vary $D_{\max}$ by ±50% — how does the critical compute threshold $F^*$ shift?
- Vary compute efficiency gains (algorithmic progress): shrink effective $F$ by 2×/4× per year — how does this interact with the phase transition?

**Layer 3:**
- Vary diffusivity $D$ — what range of $D$ values leads to saturation within 5 years of current compute scaling?
- Vary ceiling location $x_{\text{ceiling}}$ — how sensitive is $\tau^*$ to assumptions about theoretical limits?
- Model a step-change in $D$ at a given $\tau$ (architectural breakthrough) — how much does it delay saturation?

---

## 5. Data Sources (All Public)

| Source | Data provided |
|---|---|
| Hoffmann et al. 2022 (Chinchilla) | Loss curves, parameter estimates $\alpha, \beta$ |
| Kaplan et al. 2020 (OpenAI scaling laws) | Early scaling curves, compute estimates |
| Meta AI — Llama 1, 2, 3 papers | Loss vs. compute across multiple model sizes |
| GPT-4 Technical Report | Sparse but usable compute/performance points |
| Epoch AI scaling database | Compiled training compute + benchmark performance across 100+ models |
| BIG-Bench / MMLU results | Benchmark performance as proxy for $C$ |

---

## 6. Strengths and Weaknesses

**Strengths:**
- First principled mathematical treatment connecting optimization + diffusion to AI scaling
- Produces falsifiable, quantitative predictions (extrapolated confidence intervals, $F^*$ threshold)
- Phase transition result is surprising and non-obvious — not present in any existing scaling law paper
- Directly applicable to current policy and research investment decisions
- All methods are course-grounded (regression, Lagrange optimization, diffusion PDE)

**Weaknesses:**
- Chinchilla functional form may not generalize to multimodal or mixture-of-experts models
- Diffusion ceiling location ($x_{\text{ceiling}}$) is unknown — must be treated as a free parameter with sensitivity analysis
- No access to proprietary training data — must rely on published, potentially incomplete curves
- Diffusion spatial variable (task difficulty $x$) requires a task ordering assumption

---

## 7. What This Teaches That Isn't Obvious at the Outset

The central non-obvious finding this model is designed to surface:

> **The data exhaustion constraint creates a hard phase transition in optimal compute allocation that standard scaling law extrapolations structurally miss — meaning frontier projections are not just statistically uncertain but are built on a misspecified model.**

Additionally: the diffusion framework reveals that capability saturation has a characteristic timescale derivable from first principles, rather than being an unknowable emergent phenomenon. This gives a mathematical handle on the "will it keep going?" question that is currently answered only by intuition and extrapolation.

---

## 8. Proposed Timeline

| Week | Task |
|---|---|
| Week 1 | Data collection; fit Layer 1 regression; produce extrapolation confidence intervals |
| Week 2 | Layer 2 optimization; derive $F^*$ phase transition; sensitivity on $D_{\max}$ |
| Week 3 | Layer 3 diffusion model; numerical solution; saturation timescale analysis |
| Week 4 | Sensitivity analysis across all layers; write-up; figures |

---

## 9. Target Venue (if submitted for publication)

- **Primary:** NeurIPS 2026 (main track or datasets & benchmarks)
- **Secondary:** ICML 2026, or *Nature Machine Intelligence*
- **Workshop:** NeurIPS 2026 ML for Physical Sciences, or Scaling Laws workshop

---

## References (to read)

- Hoffmann et al. (2022). *Training Compute-Optimal Large Language Models* (Chinchilla)
- Kaplan et al. (2020). *Scaling Laws for Neural Language Models*
- Aschenbrenner, L. (2024). *Situational Awareness*
- Meng, X.-L. (2018). *Statistical paradises and paradoxes in big data*
- Epoch AI. *Scaling trends in large language models* (database)
- Muennighoff et al. (2023). *Scaling Data-Constrained Language Models*
