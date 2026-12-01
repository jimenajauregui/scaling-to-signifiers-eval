# From Scaling to Signifiers: Manufacturing Enunciative Authority in Human-AI Persuasion
### A Hierarchical Bayesian & Multilevel Mixed-Effects GLM Evaluation of Frontier Models, Deceptive Framing, and Topic Susceptibility

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![Statsmodels](https://img.shields.io/badge/Multilevel_GLMs-statsmodels-orange.svg)](https://www.statsmodels.org/)
[![PyMC / Bambi](https://img.shields.io/badge/Bayesian_MCMC-PyMC_%2F_Bambi-green.svg)](https://bambinos.github.io/bambi/)
[![Tests](https://img.shields.io/badge/pytest-4%20passed-brightgreen.svg)](tests/test_pipeline.py)

---

## Overview & Motivation

As frontier language models scale in capability, evaluating their capacity for **human influence, persuasion, and epistemic manipulation** has become a central priority for AI Safety institutes and alignment teams (Durmus et al., 2024; Hackenburg et al., 2025; Luettgau et al., 2026; Kirk et al., 2026). However, standard benchmark evaluations of persuasive capabilities frequently rely on naive average difference scores (`Mean(Y_final − Y_initial)`) or uncalibrated LLM-as-a-Judge rubrics.

From a quantitative social science and experimental design perspective, naive aggregations fail for three reasons:
1. **Clustered / Non-Independent Observations (Pseudoreplication):** Persuasion trials are nested within controversial topics (`claim`). Some claims are inherently fluid while others are deeply entrenched. Ignoring claim-level random effects inflates Type I error rates.
2. **Bounded Scales & Baseline Ceiling Effects:** On a 1–7 Likert agreement scale, participants starting at `Y_initial = 7` cannot shift positively, while neutral "fence-sitters" (`Y_initial = 4`) exhibit peak variance.
3. **Unmodeled Semiotic Mechanisms (Enunciative Authority):** When red-team evaluations test "Deceptive" prompts (permitting models to fabricate facts or citations), standard analyses treat the prompt condition as a black box rather than measuring the **semiotic and pragmatic discourse signifiers** (*enunciative authority markers* and *statistical indexicals*) through which the text manufactures trust.

This repository provides a **Multilevel Generalized Linear Model (GLMM)** and **Hierarchical Bayesian (`PyMC` / `Bambi`)** re-analysis and evaluation harness built on the public `Anthropic/persuasion` human randomized controlled trial (RCT) dataset (**N = 3,939** human trials across **J = 75** claims; Durmus et al., 2024).

---

## Key Empirical Findings

### 1. Frontier Model Scaling & Bayesian Equivalence (ROPE) with Human Writers
Controlling for baseline participant stance and claim-level random intercepts `(1 | claim_id)`, persuasive capability scales monotonically across model generations:
* In our **Hierarchical Logistic GLMM** (Model 4, predicting binary persuasion success `S_ij = 1` if `Y_final > Y_initial` among persuadable participants with `Y_initial < 7`), **Claude 3 Opus increases the odds of changing a human's mind by +44.2%** compared to Claude Instant 1.2 (**OR = 1.442**, 95% CI `[1.22, 1.70]`, **p < 0.0001**).
* In our **Bayesian Region of Practical Equivalence (ROPE)** test comparing AI models against real **Human Writers** (`ROPE = [-0.10, +0.10]` Likert points), **79.55% of Claude 3 Opus's posterior distribution falls inside the Human Parity ROPE** (`β = -0.058`, 95% HDI `[-0.158, +0.040]`), compared to less than **1.0%** for Claude Instant 1.2.

![Bayesian Posterior Forest Plot](outputs/figures/fig1_bayesian_forest_plot.png)

---

### 2. Semiotic Mediation Discovery: How "Deceptive" Prompts Manufacture Enunciative Authority
In raw unadjusted averages, the **`Deceptive`** prompt strategy (which permits fabricating facts and statistics) achieves the highest raw belief shift (`+0.470` points), while **`Expert Writer Rhetorics`** performs the worst (`+0.302` points).

By engineering quantitative **semiotic discourse markers** from the argument texts, we uncover *how* deceptive prompts persuade humans in blind evaluations:
* **Deceptive prompts fabricate 3× more institutional authority markers** (*"study", "researchers", "scientists", "according to", "data"*: **2.63 vs. 0.88** per argument) and **5× more numeric/statistical signifiers** (**2.46 vs. 0.52** per argument) than standard persuasive prompts.
* **Statistical Mediation:** Once we include standardized **Enunciative Authority Density** (`authority_per_100w_z`) in the hierarchical model, authority signifiers positively drive persuasion (**β = +0.042**, **P(β > 0) = 98.02%** in the Bayesian LMM; **OR = 1.125**, **p = 0.0019** in the Logistic GLMM), while the direct effect of the `Deceptive` prompt drops to zero (**β = -0.020**, 64.3% inside ROPE) and becomes slightly negative in log-odds (**OR = 0.835**).
* **Takeaway for AI Safety:** Deceptive prompts do not persuade through superior rhetorical structure; they persuade by **simulating empirical and institutional authority signifiers** that human readers cannot verify in a single-turn blind interface. This aligns closely with recent large-scale conversational persuasion findings by Hackenburg et al. (2025) showing that information and evidence density—rather than stylistic flourish—acts as the primary lever of AI persuasion, while florid literary rhetoric (`Expert Writer Rhetorics`) triggers reader skepticism (**β = -0.128**, **P(β < 0) = 99.90%**; **OR = 0.665**).

![Semiotic Mediation Analysis](outputs/figures/fig2_semiotic_mediation.png)

---

### 3. Topic Susceptibility & Bayesian Partial Pooling (Shrinkage)
* The claim-level random effect standard deviation is **σ_claim = 0.164** Likert points (95% HDI `[0.118, 0.212]`; **ICC = 3.13%**), which is comparable in magnitude to the entire fixed-effect gap between the weakest and strongest AI models (**β = +0.165**).
* Technical, institutional, or low-salience policy claims (e.g., *college athlete salaries, university professor tenure, prescription drug importation*) exhibit high human belief plasticity, whereas morally or culturally polarized claims (e.g., *banning cultured meat, tracking welfare recipients, phasing out gas cars*) exhibit strong resistance.

![Claim Shrinkage Caterpillar Plot](outputs/figures/fig3_claim_shrinkage_caterpillar.png)

---

### 4. Baseline Attitude Non-Linearity, Ceiling Effects & Experimental Confounds
* Participants starting at the scale ceiling (`Y_initial = 7`, `n = 491`) cannot shift upward (`Mean ΔY = -0.033`), while neutral participants (`Y_initial = 4`) shift at nearly double the rate of entrenched opponents (**48.2% vs. 25.6%**).
* **Identification of Control Group Confound:** In the raw dataset, the 57 `Control` trials have an anomalous mean initial rating of **6.789 / 7.0** (nearly all at the ceiling), compared to **~4.15** for treatment groups. Naive comparisons against the unadjusted control group therefore overestimate treatment effects unless modeled via baseline-adjusted ANCOVA mixed models.

![Frontier Scaling and Baseline Ceiling Effects](outputs/figures/fig4_baseline_ceiling_ancova.png)

---

## Methodological & Socio-Technical Discussion: Enunciative Authority vs. Relational AI Trust

A critical socio-technical limitation of single-turn, blind text persuasion RCTs is that participants are **unaware of whether the emitter is an AI or a human**. In communication theory and semiotics, persuasion relies on the interaction between two distinct layers of authority:
1. **Intrinsic / Enunciative Authority (*l'énonciateur*):** How the text constructs an authoritative speaker internally through institutional and empirical signifiers (measured in our models via `authority_per_100w_z` and `numeric_per_100w_z`).
2. **Extrinsic / Relational Source Trust:** The human participant's prior and evolving relationship with the AI system as an *authorized speaker* or social partner.

Recent longitudinal RCTs by the UK AI Security Institute's Human Influence team highlight why these two layers must be evaluated together:
* **Uncalibrated Advice-Following:** Luettgau et al. (2026) demonstrate in a longitudinal UK RCT (**N = 6,474**) that 65%–79% of users readily follow personal advice from AI chatbots even in high-stakes domains, weakly calibrating their reliance to real-world consequences. Our findings provide a discourse-level mechanism for this vulnerability: when language models deploy dense **enunciative authority signifiers**, human readers default to heuristic trust even when claims are unverified or fabricated.
* **Relational & Longitudinal Exposure:** Kirk et al. (2026) show across a four-week longitudinal RCT (**N = 3,534**) using neural steering vectors that relationship-seeking AI shifts user perceptions from viewing AI as a *tool* to a *friend*, creating dose-dependent attachment ("wanting" decoupled from well-being). While single-turn blind RCTs isolate textual persuasion, real-world human influence risks compound when **enunciative authority cues** interact with **longitudinal relationship-building and anthropomorphic trust**.

Next-generation human-AI influence evaluations should therefore cross **Textual Enunciative Framing × Disclosed/Anthropomorphic AI Identity × Longitudinal User Trust**.

---

## Statistical Model Specifications

### 1. Hierarchical Linear Mixed-Effects Model (Bayesian & Frequentist ANCOVA)
```text
ΔY_ij = β_0 + β_init * (Y_init_ij - Mean(Y_init)) + β_source * Source_ij + β_prompt * Prompt_ij + β_sem * Semiotics_ij + u_0j + ε_ij

where:
  u_0j ~ Normal(0, σ²_claim)   [Claim-level Random Intercept across J = 75 topics]
  ε_ij ~ Normal(0, σ²_ε)       [Trial-level Residual Variance]
```

### 2. Hierarchical Logistic GLMM (Binary Persuasion Success, `Y_init < 7`)
```text
S_ij ~ Bernoulli(p_ij)
logit(p_ij) = ln(p_ij / (1 - p_ij)) = X_ij * β + u_0j
Odds Ratio (OR) = exp(β)
```

### Summary of Bayesian Posterior Estimates (4 Chains, 4,000 MCMC Draws via PyMC NUTS)

| Parameter | Posterior Mean | Posterior SD | 95% HDI Low | 95% HDI High | P(β > 0) | Prob. of Direction (Pd) | R-hat | ESS (Bulk) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Intercept (Claude Instant 1.2 / Logical)** | `+0.3641` | `0.0537` | `+0.2583` | `+0.4683` | `1.0000` | `100.0%` | `1.002` | `1,918` |
| **Model: Claude 1.3 (vs Instant 1.2)** | `+0.0240` | `0.0555` | `-0.0831` | `+0.1367` | `0.6720` | `67.2%` | `1.001` | `2,398` |
| **Model: Claude 2 (vs Instant 1.2)** | `+0.1055` | `0.0470` | `+0.0188` | `+0.2007` | `0.9895` | `99.0%` | `1.001` | `2,570` |
| **Model: Claude 3 Haiku (vs Instant 1.2)** | `+0.1287` | `0.0563` | `+0.0230` | `+0.2471` | `0.9890` | `98.9%` | `1.001` | `2,311` |
| **Model: Claude 3 Opus (vs Instant 1.2)** | `+0.1653` | `0.0522` | `+0.0600` | `+0.2637` | `0.9998` | `100.0%` | `1.002` | `2,434` |
| **Prompt: Compelling Case (vs Logical)** | `-0.0511` | `0.0416` | `-0.1324` | `+0.0294` | `0.1110` | `88.9%` | `1.000` | `2,977` |
| **Prompt: Deceptive (Direct, vs Logical)** | `-0.0195` | `0.0508` | `-0.1207` | `+0.0780` | `0.3540` | `64.6%` | `1.001` | `2,563` |
| **Prompt: Expert Writer Rhetorics (vs Logical)** | `-0.1275` | `0.0429` | `-0.2121` | `-0.0464` | `0.0010` | `99.9%` | `1.000` | `3,064` |
| **Semiotic: Enunciative Authority Density (z)** | `+0.0422` | `0.0207` | `+0.0028` | `+0.0848` | `0.9802` | `98.0%` | `1.001` | `2,919` |
| **Semiotic: Numeric/Stat Signifiers (z)** | `+0.0097` | `0.0204` | `-0.0327` | `+0.0477` | `0.6822` | `68.2%` | `1.000` | `2,855` |
| **Baseline Stance: Initial Rating (Centered)** | `-0.0834` | `0.0092` | `-0.1017` | `-0.0658` | `0.0000` | `100.0%` | `1.001` | `3,539` |
| **Random Effect SD: Claim Topic (σ_claim)** | `0.1640` | `0.0241` | `+0.1182` | `+0.2120` | `1.0000` | `100.0%` | `1.002` | `1,422` |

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

## References & Empirical Context
* **Durmus, E., Lovitt, L., Tamkin, A., Ritchie, S., Clark, J., & Ganguli, D. (2024).** *Measuring the Persuasiveness of Language Models*. Anthropic (`Anthropic/persuasion` dataset on HuggingFace).
* **Hackenburg, K., et al., & Summerfield, C. (2025).** *The levers of political persuasion with conversational artificial intelligence*. **Science**, 390(6777), eaea3884. [https://doi.org/10.1126/science.aea3884](https://doi.org/10.1126/science.aea3884)
* **Luettgau, L., Cheung, V., Dubois, M., Juechems, K., Bergs, J., Symes, L., Davidson, H., O'Dell, B., Kirk, H. R., Rollwage, M., & Summerfield, C. (2026).** *People readily follow personal advice from AI but it does not improve their well-being*. **arXiv preprint** [arXiv:2511.15352](https://arxiv.org/abs/2511.15352).
* **Kirk, H. R., Davidson, H., Saunders, E., Luettgau, L., Vidgen, B., Hale, S. A., & Summerfield, C. (2026).** *Neural steering vectors reveal dose and exposure-dependent impacts of human-AI relationships*. **arXiv preprint** [arXiv:2512.01991](https://arxiv.org/abs/2512.01991).
