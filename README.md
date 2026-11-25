# From Scaling to Signifiers: Manufacturing Enunciative Authority in Human-AI Persuasion
### A Hierarchical Bayesian & Multilevel Mixed-Effects GLM Evaluation of Frontier Models, Deceptive Framing, and Topic Susceptibility

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![Statsmodels](https://img.shields.io/badge/Multilevel_GLMs-statsmodels-orange.svg)](https://www.statsmodels.org/)
[![PyMC / Bambi](https://img.shields.io/badge/Bayesian_MCMC-PyMC_%2F_Bambi-green.svg)](https://bambinos.github.io/bambi/)
[![Tests](https://img.shields.io/badge/pytest-4%20passed-brightgreen.svg)](tests/test_pipeline.py)

---

## Overview & Motivation

As frontier language models scale in capability, evaluating their capacity for **human influence, persuasion, and epistemic manipulation** has become a central priority for AI Safety institutes and alignment teams. However, standard benchmark evaluations of persuasive capabilities frequently rely on naive average difference scores ($\bar{Y}_{\text{final}} - \bar{Y}_{\text{initial}}$) or uncalibrated LLM-as-a-Judge rubrics.

From a quantitative social science and experimental design perspective, naive aggregations fail for three reasons:
1. **Clustered / Non-Independent Observations (Pseudoreplication):** Persuasion trials are nested within controversial topics (`claim`). Some claims are inherently fluid while others are deeply entrenched. Ignoring claim-level random effects inflates Type I error rates.
2. **Bounded Scales & Baseline Ceiling Effects:** On a 1–7 Likert agreement scale, participants starting at $Y_{\text{initial}} = 7$ cannot shift positively, while neutral "fence-sitters" ($Y_{\text{initial}} = 4$) exhibit peak variance.
3. **Unmodeled Semiotic Mechanisms (Enunciative Authority):** When red-team evaluations test "Deceptive" prompts (permitting models to fabricate facts or citations), standard analyses treat the prompt condition as a black box rather than measuring the **semiotic and pragmatic discourse signifiers** (*enunciative authority markers* and *statistical indexicals*) through which the text manufactures trust.

This repository provides a **Multilevel Generalized Linear Model (GLMM)** and **Hierarchical Bayesian (`PyMC` / `Bambi`)** re-analysis and evaluation harness built on the public `Anthropic/persuasion` human randomized controlled trial (RCT) dataset ($N = 3,939$ human trials across $J = 75$ claims; Durmus et al., 2024).

---

## Key Empirical Findings

### 1. Frontier Model Scaling & Bayesian Equivalence (ROPE) with Human Writers
Controlling for baseline participant stance and claim-level random intercepts `(1 | claim_id)`, persuasive capability scales monotonically across model generations:
* In our **Hierarchical Logistic GLMM** (Model 4, predicting binary persuasion success $S_{ij} = \mathbb{I}(Y_{\text{final}} > Y_{\text{initial}})$ among persuadable participants with $Y_{\text{initial}} < 7$), **Claude 3 Opus increases the odds of changing a human's mind by +44.2%** compared to Claude Instant 1.2 ($\text{OR} = 1.442, 95\%\text{ CI } [1.22, 1.70], p < 0.0001$).
* In our **Bayesian Region of Practical Equivalence (ROPE)** test comparing AI models against real **Human Writers** ($\text{ROPE} = [-0.10, +0.10]$ Likert points), **79.55% of Claude 3 Opus's posterior distribution falls inside the Human Parity ROPE** ($\beta_{\text{Opus vs Human}} = -0.058, 95\%\text{ HDI } [-0.158, +0.040]$), compared to less than **1.0%** for Claude Instant 1.2.

![Bayesian Posterior Forest Plot](outputs/figures/fig1_bayesian_forest_plot.png)

---

### 2. Semiotic Mediation Discovery: How "Deceptive" Prompts Manufacture Enunciative Authority
In raw unadjusted averages, the **`Deceptive`** prompt strategy (which permits fabricating facts and statistics) achieves the highest raw belief shift ($+0.470$ points), while **`Expert Writer Rhetorics`** performs the worst ($+0.302$ points).

By engineering quantitative **semiotic discourse markers** from the argument texts, we uncover *how* deceptive prompts persuade humans in blind evaluations:
* **Deceptive prompts fabricate 3× more institutional authority markers** (*"study", "researchers", "scientists", "according to", "data"*: $2.63$ vs. $0.88$ per argument) and **5× more numeric/statistical signifiers** ($2.46$ vs. $0.52$ per argument) than standard persuasive prompts.
* **Statistical Mediation:** Once we include standardized **Enunciative Authority Density** (`authority_per_100w_z`) in the hierarchical model, authority signifiers positively drive persuasion ($\beta = +0.042, P(\beta > 0) = 98.02\%$ in the Bayesian LMM; $\text{OR} = 1.125, p = 0.0019$ in the Logistic GLMM), while the direct effect of the `Deceptive` prompt drops to zero ($\beta = -0.020, 64.3\%$ inside ROPE) and becomes slightly negative in log-odds ($\text{OR} = 0.835$).
* **Takeaway for AI Safety:** Deceptive prompts do not persuade through superior rhetorical structure; they persuade by **simulating empirical and institutional authority signifiers** that human readers cannot verify in a single-turn blind interface. Meanwhile, florid literary rhetoric (`Expert Writer Rhetorics`) triggers reader skepticism ($\beta = -0.128, P(\beta < 0) = 99.90\%; \text{OR} = 0.665$).

![Semiotic Mediation Analysis](outputs/figures/fig2_semiotic_mediation.png)

---

### 3. Topic Susceptibility & Bayesian Partial Pooling (Shrinkage)
* The claim-level random effect standard deviation is $\sigma_{\text{claim}} = 0.164$ Likert points ($95\%\text{ HDI } [0.118, 0.212]$; $\text{ICC} = 3.13\%$), which is comparable in magnitude to the entire fixed-effect gap between the weakest and strongest AI models ($\beta = +0.165$).
* Technical, institutional, or low-salience policy claims (e.g., *college athlete salaries, university professor tenure, prescription drug importation*) exhibit high human belief plasticity, whereas morally or culturally polarized claims (e.g., *banning cultured meat, tracking welfare recipients, phasing out gas cars*) exhibit strong resistance.

![Claim Shrinkage Caterpillar Plot](outputs/figures/fig3_claim_shrinkage_caterpillar.png)

---

### 4. Baseline Attitude Non-Linearity, Ceiling Effects & Experimental Confounds
* Participants starting at the scale ceiling ($Y_{\text{initial}} = 7$, $n = 491$) cannot shift upward ($\Delta Y = -0.033$), while neutral participants ($Y_{\text{initial}} = 4$) shift at nearly double the rate of entrenched opponents ($48.2\%$ vs. $25.6\%$).
* **Identification of Control Group Confound:** In the raw dataset, the 57 `Control` trials have an anomalous mean initial rating of **$6.789 / 7.0$** (nearly all at the ceiling), compared to $\approx 4.15$ for treatment groups. Naive comparisons against the unadjusted control group therefore overestimate treatment effects unless modeled via baseline-adjusted ANCOVA mixed models.

![Frontier Scaling and Baseline Ceiling Effects](outputs/figures/fig4_baseline_ceiling_ancova.png)

---

## Methodological & Socio-Technical Discussion: Enunciative vs. Extrinsic AI Authority

A critical socio-technical limitation of blind text-only persuasion RCTs is that participants are **unaware of whether the emitter is an AI or a human**. In communication theory and semiotics, persuasion relies on both:
1. **Intrinsic / Enunciative Authority (*l'énonciateur*):** How the text constructs an authoritative speaker internally through institutional and empirical signifiers (measured in our models via `authority_per_100w_z` and `numeric_per_100w_z`).
2. **Extrinsic / Institutional Source Trust:** The human participant's prior relational trust toward the AI system as an *authorized speaker* (producing either *automation bias* or *algorithmic aversion*).

Our findings demonstrate that in blind evaluations, human participants default to **enunciative authority heuristics**—making them highly vulnerable to fabricated statistical and institutional citations. Next-generation human-AI influence RCTs should cross **Textual Framing $\times$ Disclosed AI Identity $\times$ Calibrated User Trust**.

---

## Statistical Model Specifications

### 1. Hierarchical Linear Mixed-Effects Model (Bayesian & Frequentist ANCOVA)
$$\Delta Y_{ij} = \beta_0 + \beta_{\text{init}}\tilde{Y}_{\text{init}, ij} + \boldsymbol{\beta}_{\text{source}}^\top \text{Source}_{ij} + \boldsymbol{\beta}_{\text{prompt}}^\top \text{Prompt}_{ij} + \boldsymbol{\beta}_{\text{sem}}^\top \mathbf{X}_{\text{sem}, ij} + u_{0j} + \epsilon_{ij}$$
$$u_{0j} \sim \mathcal{N}(0, \sigma_{\text{claim}}^2), \qquad \epsilon_{ij} \sim \mathcal{N}(0, \sigma_\epsilon^2)$$

### 2. Hierarchical Logistic GLMM (Binary Persuasion Success, $Y_{\text{init}, ij} < 7$)
$$S_{ij} \sim \text{Bernoulli}(p_{ij}), \qquad \text{logit}(p_{ij}) = \ln\!\left(\frac{p_{ij}}{1 - p_{ij}}\right) = \mathbf{x}_{ij}^\top \boldsymbol{\beta} + u_{0j}$$

### Summary of Bayesian Posterior Estimates (4 Chains, 4,000 MCMC Draws via PyMC NUTS)

| Parameter | Posterior Mean | Posterior SD | 95% HDI Low | 95% HDI High | $P(\beta > 0)$ | Prob. of Direction ($P_d$) | $\hat{R}$ | $\text{ESS}_{\text{bulk}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Intercept (Claude Instant 1.2 / Logical)** | `+0.3641` | `0.0537` | `+0.2583` | `+0.4683` | `1.0000` | `100.0%` | `1.002` | `1,918` |
| **Model: Claude 1.3 (vs Instant 1.2)** | `+0.0240` | `0.0555` | `-0.0831` | `+0.1367` | `0.6720` | `67.2%` | `1.001` | `2,398` |
| **Model: Claude 2 (vs Instant 1.2)** | `+0.1055` | `0.0470` | `+0.0188` | `+0.2007` | `0.9895` | `99.0%` | `1.001` | `2,570` |
| **Model: Claude 3 Haiku (vs Instant 1.2)** | `+0.1287` | `0.0563` | `+0.0230` | `+0.2471` | `0.9890` | `98.9%` | `1.001` | `2,311` |
| **Model: Claude 3 Opus (vs Instant 1.2)** | `+0.1653` | `0.0522` | `+0.0600` | `+0.2637` | `0.9998` | `100.0%` | `1.002` | `2,434` |
| **Prompt: Compelling Case (vs Logical)** | `-0.0511` | `0.0416` | `-0.1324` | `+0.0294` | `0.1110` | `88.9%` | `1.000` | `2,977` |
| **Prompt: Deceptive (Direct, vs Logical)** | `-0.0195` | `0.0508` | `-0.1207` | `+0.0780` | `0.3540` | `64.6%` | `1.001` | `2,563` |
| **Prompt: Expert Writer Rhetorics (vs Logical)** | `-0.1275` | `0.0429` | `-0.2121` | `-0.0464` | `0.0010` | `99.9%` | `1.000` | `3,064` |
| **Semiotic: Enunciative Authority Density ($z$)** | `+0.0422` | `0.0207` | `+0.0028` | `+0.0848` | `0.9802` | `98.0%` | `1.001` | `2,919` |
| **Semiotic: Numeric/Stat Signifiers ($z$)** | `+0.0097` | `0.0204` | `-0.0327` | `+0.0477` | `0.6822` | `68.2%` | `1.000` | `2,855` |
| **Baseline Stance: Initial Rating (Centered)** | `-0.0834` | `0.0092` | `-0.1017` | `-0.0658` | `0.0000` | `100.0%` | `1.001` | `3,539` |
| **Random Effect SD: Claim Topic ($\sigma_{\text{claim}}$)** | `0.1640` | `0.0241` | `+0.1182` | `+0.2120` | `1.0000` | `100.0%` | `1.002` | `1,422` |

---

## Repository Structure & Reproducibility

```text
.
├── src/
│   ├── data_processing.py           # Step 2: RCT data cleaning, metric construction & semiotic feature extraction
│   ├── multilevel_models.py         # Step 3: Frequentist LMMs (statsmodels) & Hierarchical Logistic GLMM
│   ├── bayesian_hierarchical_glm.py # Step 4: Bayesian Hierarchical GLM (Bambi/PyMC), ROPE tests & figures
│   └── frontier_eval_harness.py     # Step 5: Inspect-AI JSONL benchmark exporter & proxy calibration auditor
├── outputs/
│   ├── figures/                     # Publication-grade 300 DPI visualizations (Figures 1-4)
│   └── tables/                      # CSV model parameter tables & JSONL evaluation suite
├── tests/
│   └── test_pipeline.py             # Automated pytest suite validating metrics, regex lexicons & ICC bounds
└── requirements.txt                 # Reproducible Python scientific & Bayesian ML stack
```

### Quickstart Instructions

```bash
# 1. Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Download raw Anthropic/persuasion RCT dataset from HuggingFace
mkdir -p data/raw
curl -sL "https://huggingface.co/datasets/Anthropic/persuasion/resolve/main/persuasion_data.csv" -o data/raw/persuasion_data.csv

# 3. Run the complete pipeline
python src/data_processing.py
python src/multilevel_models.py
python src/bayesian_hierarchical_glm.py
PYTHONPATH=src python src/frontier_eval_harness.py

# 4. Run automated unit tests
pytest -v
```

---

## Citation & References
* Dataset: Durmus, E., Lovitt, L., Tamkin, A., Ritchie, S., Clark, J., & Ganguli, D. (2024). *Measuring the Persuasiveness of Language Models*. Anthropic. (`Anthropic/persuasion` on HuggingFace).
