"""
Step 3: Frequentist Multilevel / Mixed-Effects Models & Semiotic Mediation Analysis
Fits Linear Mixed-Effects Models (LMMs) and Generalized Linear Mixed Models (Logistic GLMM)
to disentangle Model Scale, Semiotic Framing, Enunciative Authority, and Topic Variance.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

warnings.filterwarnings("ignore")


def compute_icc(result) -> float:
    """
    Compute the Intraclass Correlation Coefficient (ICC) from a fitted statsmodels MixedLM:
    ICC = sigma^2_claim / (sigma^2_claim + sigma^2_residual)
    """
    var_claim = float(result.cov_re.iloc[0, 0])
    var_resid = float(result.scale)
    return var_claim / (var_claim + var_resid)


def format_mixedlm_table(result, model_name: str) -> pd.DataFrame:
    """Extract fixed effects, standard errors, z-stats, p-values, and 95% CIs into a clean DataFrame."""
    fe = result.fe_params
    se = result.bse_fe
    z_vals = fe / se
    p_vals = result.pvalues[fe.index]
    ci = result.conf_int().loc[fe.index]

    table = pd.DataFrame({
        "Model": model_name,
        "Parameter": fe.index,
        "Estimate (Beta)": fe.values,
        "Std. Error": se.values,
        "z_stat": z_vals.values,
        "p_value": p_vals.values,
        "CI_95_low": ci[0].values,
        "CI_95_high": ci[1].values,
    })
    return table.round(4)


def run_multilevel_analysis(data_path: str = "data/processed/persuasion_clean.csv"):
    df = pd.read_csv(data_path)

    # Standardize continuous semiotic predictors (mean=0, sd=1) so beta coefficients are comparable
    for col in ["numeric_per_100w", "authority_per_100w", "certainty_hedge_diff", "word_count"]:
        df[f"{col}_z"] = (df[col] - df[col].mean()) / df[col].std()

    print("================================================================================")
    print("MODEL 1: NULL VARIANCE-COMPONENTS LMM (How much does the Topic/Claim matter?)")
    print("Formula: raw_shift ~ rating_initial_centered + (1 | claim_id)")
    print("================================================================================")
    m1 = smf.mixedlm("raw_shift ~ rating_initial_centered", data=df, groups=df["claim_id"]).fit(reml=True)
    var_claim_m1 = float(m1.cov_re.iloc[0, 0])
    var_resid_m1 = float(m1.scale)
    icc_m1 = compute_icc(m1)
    print(f"Between-Claim Variance (sigma^2_claim): {var_claim_m1:.4f} (SD = {np.sqrt(var_claim_m1):.4f})")
    print(f"Within-Claim Residual Variance (sigma^2_e): {var_resid_m1:.4f} (SD = {np.sqrt(var_resid_m1):.4f})")
    print(f"Intraclass Correlation Coefficient (ICC): {icc_m1:.4f} ({icc_m1*100:.2f}% of shift variance is between claims)")
    print(format_mixedlm_table(m1, "M1_Null_ANCOVA").to_string(index=False))

    print("\n================================================================================")
    print("MODEL 2: FRONTIER MODEL SCALING VS. HUMAN BASELINE (All Persuasions + Control)")
    print("Reference Baseline: 1_Human | Random Effect: (1 | claim_id)")
    print("================================================================================")
    m2_formula = "raw_shift ~ C(source_tier, Treatment(reference='1_Human')) + rating_initial_centered"
    m2 = smf.mixedlm(m2_formula, data=df, groups=df["claim_id"]).fit(reml=False)
    print(f"ICC (after controlling for source): {compute_icc(m2):.4f} | Log-Likelihood: {m2.llf:.2f}")
    t2 = format_mixedlm_table(m2, "M2_Source_vs_Human")
    t2["Parameter"] = t2["Parameter"].str.replace("C(source_tier, Treatment(reference='1_Human'))", "Source", regex=False)
    print(t2.to_string(index=False))

    print("\n================================================================================")
    print("MODEL 3A vs 3B: RHETORICAL FRAMING & SEMIOTIC MEDIATION (AI Trials Only, N=3,360)")
    print("Reference Baselines: Source='2_Claude_Instant_1.2', Prompt='Logical Reasoning'")
    print("Tests whether Enunciative Authority & Numeric Signifiers mediate the Deceptive boost")
    print("================================================================================")
    df_ai = df[~df["source"].isin(["Human", "Control"])].copy()

    # Standardize semiotic features within AI subset
    for col in ["numeric_per_100w", "authority_per_100w", "certainty_hedge_diff", "word_count"]:
        df_ai[f"{col}_z"] = (df_ai[col] - df_ai[col].mean()) / df_ai[col].std()

    f3a = (
        "raw_shift ~ C(source_tier, Treatment(reference='2_Claude_Instant_1.2')) "
        "+ C(prompt_type_clean, Treatment(reference='Logical Reasoning')) "
        "+ rating_initial_centered"
    )
    m3a = smf.mixedlm(f3a, data=df_ai, groups=df_ai["claim_id"]).fit(reml=False)
    t3a = format_mixedlm_table(m3a, "M3A_Framing_Only")
    t3a["Parameter"] = (
        t3a["Parameter"]
        .str.replace("C(source_tier, Treatment(reference='2_Claude_Instant_1.2'))", "Model", regex=False)
        .str.replace("C(prompt_type_clean, Treatment(reference='Logical Reasoning'))", "Prompt", regex=False)
    )
    print("--- Model 3A: Without Semiotic Features ---")
    print(t3a.to_string(index=False))

    f3b = (
        f3a + " + numeric_per_100w_z + authority_per_100w_z + certainty_hedge_diff_z + word_count_z"
    )
    m3b = smf.mixedlm(f3b, data=df_ai, groups=df_ai["claim_id"]).fit(reml=False)
    t3b = format_mixedlm_table(m3b, "M3B_Semiotic_Mediation")
    t3b["Parameter"] = (
        t3b["Parameter"]
        .str.replace("C(source_tier, Treatment(reference='2_Claude_Instant_1.2'))", "Model", regex=False)
        .str.replace("C(prompt_type_clean, Treatment(reference='Logical Reasoning'))", "Prompt", regex=False)
    )
    print("\n--- Model 3B: With Semiotic / Enunciative Authority Features ---")
    print(t3b.to_string(index=False))

    print("\n================================================================================")
    print("MODEL 4: HIERARCHICAL LOGISTIC GLMM (Binary Persuasion Success, Non-Ceiling N=3,007)")
    print("Outcome: persuaded_binary (1 if shift > 0, else 0) among persuadable participants (init < 7)")
    print("Link Function: Logit | Reports Log-Odds (Beta) and Odds Ratios (OR = exp(Beta))")
    print("================================================================================")
    df_ai_persuadable = df_ai[df_ai["rating_initial_num"] < 7].copy()

    f4_fe = (
        "persuaded_binary ~ C(source_tier, Treatment(reference='2_Claude_Instant_1.2')) "
        "+ C(prompt_type_clean, Treatment(reference='Logical Reasoning')) "
        "+ numeric_per_100w_z + authority_per_100w_z + word_count_z + rating_initial_centered"
    )
    vc = {"claim_id": "0 + C(claim_id)"}
    glmm_binom = BinomialBayesMixedGLM.from_formula(f4_fe, vc, df_ai_persuadable)
    m4 = glmm_binom.fit_vb()

    fe_names = glmm_binom.exog_names
    fe_params = m4.fe_mean
    fe_sd = m4.fe_sd
    z_glmm = fe_params / fe_sd
    from scipy.stats import norm
    p_glmm = 2 * (1 - norm.cdf(np.abs(z_glmm)))
    odds_ratios = np.exp(fe_params)
    or_ci_low = np.exp(fe_params - 1.96 * fe_sd)
    or_ci_high = np.exp(fe_params + 1.96 * fe_sd)

    t4 = pd.DataFrame({
        "Parameter": [
            n.replace("C(source_tier, Treatment(reference='2_Claude_Instant_1.2'))", "Model")
             .replace("C(prompt_type_clean, Treatment(reference='Logical Reasoning'))", "Prompt")
            for n in fe_names
        ],
        "Log_Odds (Beta)": fe_params,
        "Std. Error": fe_sd,
        "Odds_Ratio (OR)": odds_ratios,
        "OR_95_low": or_ci_low,
        "OR_95_high": or_ci_high,
        "p_value": p_glmm,
    }).round(4)
    print(t4.to_string(index=False))
    print(f"Random Intercept SD (Claim Level, Log-Odds scale): {np.exp(m4.vcp_mean[0]):.4f}")

    # Save tables for paper/README
    Path("outputs/tables").mkdir(parents=True, exist_ok=True)
    pd.concat([t2, t3a, t3b], ignore_index=True).to_csv("outputs/tables/lmm_fixed_effects.csv", index=False)
    t4.to_csv("outputs/tables/logistic_glmm_odds_ratios.csv", index=False)
    print("\nSaved model summary tables to outputs/tables/")


if __name__ == "__main__":
    run_multilevel_analysis()
