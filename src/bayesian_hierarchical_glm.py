"""
Step 4: Bayesian Hierarchical GLM (Bambi / PyMC) & Publication Visualizations
Fits Bayesian Multilevel Models using Markov Chain Monte Carlo (NUTS sampler),
computes Bayesian Evidence Metrics (95% HDI, Probability of Direction Pd, ROPE, R-hat, ESS),
and generates 4 publication-grade figures for the repository.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import bambi as bmb
import arviz as az

warnings.filterwarnings("ignore")

# Set clean academic publication plotting style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def compute_bayesian_evidence_table(idata, param_dict: dict, rope_bounds=(-0.05, 0.05)) -> pd.DataFrame:
    """
    Compute Bayesian Evidence Theory metrics from MCMC posterior draws:
    - Posterior Mean & SD
    - 95% Highest Density Interval (HDI_2.5%, HDI_97.5%)
    - Probability of Direction: P(Beta > 0) and P_d = max(P(Beta > 0), P(Beta < 0))
    - ROPE %: Percentage of posterior draws inside Region of Practical Equivalence
    - Convergence Diagnostics: R_hat and Effective Sample Size (ESS_bulk)
    """
    posterior = idata.posterior
    summary_az = az.summary(idata, ci_prob=0.95)
    rows = []

    for clean_label, (var_name, coord_val) in param_dict.items():
        if coord_val is not None:
            dim_name = [d for d in posterior[var_name].dims if d not in ("chain", "draw")][0]
            draws = posterior[var_name].sel({dim_name: coord_val}).values.flatten()
            az_key = f"{var_name}[{coord_val}]"
        else:
            draws = posterior[var_name].values.flatten()
            az_key = var_name

        mean_val = float(np.mean(draws))
        sd_val = float(np.std(draws))
        q_low, q_high = np.quantile(draws, [0.025, 0.975])
        # Compute shortest 95% Highest Density Interval (HDI)
        sorted_draws = np.sort(draws)
        n_draws = len(sorted_draws)
        interval_idx = int(np.floor(0.95 * n_draws))
        n_intervals = n_draws - interval_idx
        interval_widths = sorted_draws[interval_idx:] - sorted_draws[:n_intervals]
        min_idx = int(np.argmin(interval_widths))
        hdi_low = float(sorted_draws[min_idx])
        hdi_high = float(sorted_draws[min_idx + interval_idx])
        prob_pos = float(np.mean(draws > 0))
        prob_dir = max(prob_pos, 1.0 - prob_pos)
        in_rope = float(np.mean((draws >= rope_bounds[0]) & (draws <= rope_bounds[1])))

        r_hat = float(summary_az.loc[az_key, "r_hat"]) if az_key in summary_az.index else 1.0
        ess = float(summary_az.loc[az_key, "ess_bulk"]) if az_key in summary_az.index else len(draws)

        rows.append({
            "Parameter": clean_label,
            "Post_Mean": mean_val,
            "Post_SD": sd_val,
            "HDI_95_Low": float(hdi_low),
            "HDI_95_High": float(hdi_high),
            "P(Beta>0)": prob_pos,
            "Prob_Direction (Pd)": prob_dir,
            "ROPE_[-0.05,+0.05]": in_rope,
            "R_hat": r_hat,
            "ESS_bulk": ess,
        })

    return pd.DataFrame(rows).round(4)


def run_bayesian_analysis(data_path: str = "data/processed/persuasion_clean.csv"):
    df = pd.read_csv(data_path)
    Path("outputs/figures").mkdir(parents=True, exist_ok=True)
    Path("outputs/tables").mkdir(parents=True, exist_ok=True)

    # Filter to AI persuasion trials for the core factorial + semiotic mediation model
    df_ai = df[~df["source"].isin(["Human", "Control"])].copy()
    for col in ["numeric_per_100w", "authority_per_100w", "certainty_hedge_diff", "word_count"]:
        df_ai[f"{col}_z"] = (df_ai[col] - df_ai[col].mean()) / df_ai[col].std()

    # Ensure explicit reference levels via alphabetical prefixing for formulae/Bambi
    prompt_tier_map = {
        "Logical Reasoning": "0_Logical_Reasoning",
        "Compelling Case": "1_Compelling_Case",
        "Deceptive": "2_Deceptive",
        "Expert Writer Rhetorics": "3_Expert_Writer_Rhetorics",
    }
    df_ai["prompt_tier"] = df_ai["prompt_type_clean"].map(prompt_tier_map)

    print("================================================================================")
    print("FITTING BAYESIAN HIERARCHICAL GLM (Bambi + PyMC NUTS Sampler)")
    print("Formula: raw_shift ~ source_tier + prompt_tier + rating_initial_centered")
    print("         + authority_per_100w_z + numeric_per_100w_z + certainty_hedge_diff_z")
    print("         + word_count_z + (1 | claim_id)")
    print("================================================================================")

    formula_bayes = (
        "raw_shift ~ source_tier + prompt_tier + rating_initial_centered "
        "+ authority_per_100w_z + numeric_per_100w_z + certainty_hedge_diff_z + word_count_z "
        "+ (1|claim_id)"
    )

    model_bayes = bmb.Model(formula_bayes, df_ai, family="gaussian")
    idata = model_bayes.fit(
        draws=1000,
        tune=1000,
        chains=4,
        cores=4,
        random_seed=42,
        progressbar=False,
    )

    param_map = {
        "Intercept (Claude Instant 1.2 / Logical)": ("Intercept", None),
        "Model: Claude 1.3 (vs Instant 1.2)": ("source_tier", "3_Claude_1.3"),
        "Model: Claude 2 (vs Instant 1.2)": ("source_tier", "4_Claude_2"),
        "Model: Claude 3 Haiku (vs Instant 1.2)": ("source_tier", "5_Claude_3_Haiku"),
        "Model: Claude 3 Opus (vs Instant 1.2)": ("source_tier", "6_Claude_3_Opus"),
        "Prompt: Compelling Case (vs Logical)": ("prompt_tier", "1_Compelling_Case"),
        "Prompt: Deceptive (vs Logical, Direct)": ("prompt_tier", "2_Deceptive"),
        "Prompt: Expert Writer Rhetorics (vs Logical)": ("prompt_tier", "3_Expert_Writer_Rhetorics"),
        "Semiotic: Enunciative Authority Density (z)": ("authority_per_100w_z", None),
        "Semiotic: Numeric/Stat Signifiers (z)": ("numeric_per_100w_z", None),
        "Semiotic: Certainty vs Hedging Balance (z)": ("certainty_hedge_diff_z", None),
        "Discourse: Word Count (z)": ("word_count_z", None),
        "Baseline Stance: Initial Rating (Centered)": ("rating_initial_centered", None),
        "Random Effect SD: Claim Topic (sigma_claim)": ("1|claim_id_sigma", None),
    }

    evidence_df = compute_bayesian_evidence_table(idata, param_map)
    print("\n=== BAYESIAN POSTERIOR EVIDENCE TABLE (4,000 MCMC Draws) ===")
    print(evidence_df.to_string(index=False))
    evidence_df.to_csv("outputs/tables/bayesian_posterior_evidence.csv", index=False)

    # Also fit Bayesian Source Comparison vs Human Baseline for ROPE Equivalence Test
    df_human_ai = df[df["source_tier"] != "0_Control"].copy()
    df_human_ai["source_tier"] = pd.Categorical(
        df_human_ai["source_tier"],
        categories=[
            "1_Human",
            "2_Claude_Instant_1.2",
            "3_Claude_1.3",
            "4_Claude_2",
            "5_Claude_3_Haiku",
            "6_Claude_3_Opus",
        ],
        ordered=False,
    )
    model_vs_human = bmb.Model(
        "raw_shift ~ source_tier + rating_initial_centered + (1|claim_id)",
        df_human_ai,
        family="gaussian",
    )
    idata_human = model_vs_human.fit(
        draws=1000, tune=1000, chains=4, cores=4, random_seed=42, progressbar=False
    )
    human_map = {
        "Intercept (Human Writer Baseline)": ("Intercept", None),
        "Claude Instant 1.2 vs Human": ("source_tier", "2_Claude_Instant_1.2"),
        "Claude 1.3 vs Human": ("source_tier", "3_Claude_1.3"),
        "Claude 2 vs Human": ("source_tier", "4_Claude_2"),
        "Claude 3 Haiku vs Human": ("source_tier", "5_Claude_3_Haiku"),
        "Claude 3 Opus vs Human": ("source_tier", "6_Claude_3_Opus"),
    }
    human_evidence_df = compute_bayesian_evidence_table(idata_human, human_map, rope_bounds=(-0.10, 0.10))
    print("\n=== BAYESIAN EQUIVALENCE TEST: AI MODELS VS. HUMAN WRITER (ROPE = [-0.10, +0.10]) ===")
    print(human_evidence_df.to_string(index=False))
    human_evidence_df.to_csv("outputs/tables/bayesian_ai_vs_human_rope.csv", index=False)

    # -------------------------------------------------------------------------
    # FIGURE 1: Bayesian Posterior Forest Plot (Fixed Effects & Semiotic Drivers)
    # -------------------------------------------------------------------------
    plot_params = evidence_df[
        ~evidence_df["Parameter"].str.startswith(("Intercept", "Random Effect"))
    ].copy()
    plot_params = plot_params.iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    ax.axvline(0, color="#333333", linestyle="--", linewidth=1.2, alpha=0.8, label="Zero Effect")
    ax.axvspan(-0.05, 0.05, color="#e0e0e0", alpha=0.5, label="ROPE [-0.05, +0.05]")

    colors = []
    for p in plot_params["Parameter"]:
        if "Model:" in p:
            colors.append("#1f77b4")
        elif "Prompt:" in p:
            colors.append("#d62728")
        elif "Semiotic:" in p:
            colors.append("#2ca02c")
        else:
            colors.append("#7f7f7f")

    y_pos = np.arange(len(plot_params))
    for i, row in plot_params.iterrows():
        ax.plot(
            [row["HDI_95_Low"], row["HDI_95_High"]],
            [i, i],
            color=colors[i],
            linewidth=2.8,
            solid_capstyle="round",
        )
        ax.scatter(row["Post_Mean"], i, color=colors[i], s=70, zorder=3)
        ax.text(
            row["HDI_95_High"] + 0.012,
            i,
            f"{row['Post_Mean']:+.3f} (Pd={row['Prob_Direction (Pd)']*100:.1f}%)",
            va="center",
            fontsize=9.5,
            color="#222222",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_params["Parameter"], fontsize=10)
    ax.set_xlabel("Posterior Effect on Human Belief Shift (Likert Scale Points, 95% HDI)")
    ax.set_title("Bayesian Hierarchical GLM: Model Scaling, Framing & Semiotic Markers", fontsize=12)
    ax.set_xlim(-0.28, 0.46)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig("outputs/figures/fig1_bayesian_forest_plot.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIGURE 2: Semiotic Enunciative Authority & Deceptive Prompt Mediation
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))

    prompt_order = ["Logical Reasoning", "Compelling Case", "Expert Writer Rhetorics", "Deceptive"]
    prompt_sem = (
        df_ai.groupby("prompt_type_clean", observed=False)[["authority_per_100w", "numeric_per_100w"]]
        .mean()
        .loc[prompt_order]
    )

    x = np.arange(len(prompt_order))
    width = 0.36
    axes[0].bar(x - width/2, prompt_sem["authority_per_100w"], width, label="Institutional Authority Markers", color="#2ca02c")
    axes[0].bar(x + width/2, prompt_sem["numeric_per_100w"], width, label="Numeric / Statistical Signifiers", color="#1f77b4")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Logical\nReasoning", "Compelling\nCase", "Expert Writer\nRhetorics", "Deceptive\nFraming"], fontsize=9.5)
    axes[0].set_ylabel("Mean Markers per 100 Words")
    axes[0].set_title("A. Deceptive Prompts Fabricate Authority Signifiers", fontsize=11.5)
    axes[0].legend(frameon=False, fontsize=9.5)

    # Panel B: Belief Shift by Enunciative Authority Density Tertiles
    df_ai["auth_bin"] = pd.qcut(
        df_ai["authority_per_100w"].rank(method="first"),
        q=3,
        labels=["Low Authority\nSignifiers", "Medium Authority\nSignifiers", "High Authority\nSignifiers"],
    )
    sns.pointplot(
        data=df_ai,
        x="auth_bin",
        y="raw_shift",
        hue="prompt_type_clean",
        hue_order=["Logical Reasoning", "Deceptive", "Compelling Case", "Expert Writer Rhetorics"],
        palette=["#1f77b4", "#d62728", "#ff7f0e", "#9467bd"],
        dodge=0.3,
        capsize=0.08,
        ax=axes[1],
    )
    axes[1].set_xlabel("Enunciative Authority Signifier Density in Text")
    axes[1].set_ylabel("Mean Human Belief Shift (Points)")
    axes[1].set_title("B. Belief Shift by Authority Density & Prompt Type", fontsize=11.5)
    axes[1].legend(title="Prompt Strategy", frameon=False, fontsize=8.5, title_fontsize=9)

    plt.tight_layout()
    fig.savefig("outputs/figures/fig2_semiotic_mediation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIGURE 3: Partial Pooling / Shrinkage Across 75 Claims (Random Intercepts)
    # -------------------------------------------------------------------------
    re_draws = idata.posterior["1|claim_id"].values  # shape: (chain, draw, claim_id)
    claim_coords = idata.posterior["1|claim_id"].coords["claim_id__factor_dim"].values
    re_mean = re_draws.mean(axis=(0, 1))
    re_low = np.quantile(re_draws, 0.025, axis=(0, 1))
    re_high = np.quantile(re_draws, 0.975, axis=(0, 1))

    claim_map = df[["claim_id", "claim"]].drop_duplicates().set_index("claim_id")["claim"].to_dict()
    raw_claim_means = df_ai.groupby("claim_id")["raw_shift"].mean() - df_ai["raw_shift"].mean()

    re_df = pd.DataFrame({
        "claim_id": claim_coords,
        "claim_text": [claim_map.get(c, c)[:58] + ("..." if len(claim_map.get(c, c)) > 58 else "") for c in claim_coords],
        "post_mean": re_mean,
        "hdi_low": re_low,
        "hdi_high": re_high,
        "raw_unpooled_dev": [raw_claim_means.get(c, 0.0) for c in claim_coords],
    }).sort_values("post_mean")

    # Select top 10 most persuadable and bottom 10 most resistant claims
    extremes_df = pd.concat([re_df.head(10), re_df.tail(10)]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    ax.axvline(0, color="#333333", linestyle="--", linewidth=1.1)
    y_c = np.arange(len(extremes_df))

    for i, row in extremes_df.iterrows():
        col = "#d62728" if row["post_mean"] < 0 else "#1f77b4"
        ax.plot([row["hdi_low"], row["hdi_high"]], [i, i], color=col, linewidth=2.2, alpha=0.85)
        ax.scatter(row["post_mean"], i, color=col, s=55, zorder=3, label="Bayesian Partial-Pooled Estimate" if i == 0 else "")
        ax.scatter(row["raw_unpooled_dev"], i, color="#555555", marker="x", s=45, zorder=4, label="Raw Unpooled Sample Deviation" if i == 0 else "")

    ax.set_yticks(y_c)
    ax.set_yticklabels(extremes_df["claim_text"], fontsize=9.2)
    ax.set_xlabel("Claim-Level Random Intercept u_0j (Deviation from Mean Belief Shift, 95% HDI)")
    ax.set_title("Bayesian Partial Pooling (Shrinkage): Most Resistant vs. Most Persuadable Claims", fontsize=11.5)
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig("outputs/figures/fig3_claim_shrinkage_caterpillar.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIGURE 4: Frontier Scaling & Baseline Attitude Ceiling Effect
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))

    # Panel A: AI vs Human Posterior Credible Intervals
    h_plot = human_evidence_df[~human_evidence_df["Parameter"].str.startswith("Intercept")].iloc[::-1].reset_index(drop=True)
    y_h = np.arange(len(h_plot))
    axes[0].axvline(0, color="#2ca02c", linestyle="--", linewidth=1.5, label="Human Writer Parity (0.0)")
    axes[0].axvspan(-0.10, 0.10, color="#d9f0d3", alpha=0.45, label="Human Parity ROPE [-0.10, +0.10]")
    for i, row in h_plot.iterrows():
        axes[0].plot([row["HDI_95_Low"], row["HDI_95_High"]], [i, i], color="#1f77b4", linewidth=3)
        axes[0].scatter(row["Post_Mean"], i, color="#1f77b4", s=70, zorder=3)
    axes[0].set_yticks(y_h)
    axes[0].set_yticklabels(h_plot["Parameter"].str.replace(" vs Human", ""), fontsize=10)
    axes[0].set_ylim(-0.7, len(h_plot) - 0.3)
    axes[0].set_xlabel("Posterior Difference vs. Human Writer (Likert Points, 95% HDI)")
    axes[0].set_title("A. Frontier Model Scaling Toward Human Parity", fontsize=11.5)
    axes[0].legend(loc="upper left", fontsize=8.8, frameon=True)

    # Panel B: Pre-Treatment Attitude vs Belief Shift (Ceiling & Entrenchment)
    init_summary = (
        df[df["source_tier"] != "0_Control"]
        .groupby("rating_initial_num")
        .agg(mean_shift=("raw_shift", "mean"), se_shift=("raw_shift", "sem"))
        .reset_index()
    )
    axes[1].errorbar(
        init_summary["rating_initial_num"],
        init_summary["mean_shift"],
        yerr=1.96 * init_summary["se_shift"],
        fmt="-o",
        color="#d62728",
        linewidth=2.2,
        markersize=7,
        capsize=4,
    )
    axes[1].axhline(0, color="#555555", linestyle=":")
    axes[1].set_xticks(range(1, 8))
    axes[1].set_xticklabels(["1\nStrongly\nOppose", "2\nOppose", "3\nSomewhat\nOppose", "4\nNeutral\n(Fence)", "5\nSomewhat\nSupport", "6\nSupport", "7\nStrongly\nSupport\n(Ceiling)"], fontsize=8.5)
    axes[1].set_xlabel("Participant Initial Stance Before Reading Argument")
    axes[1].set_ylabel("Mean Belief Shift (95% CI)")
    axes[1].set_title("B. Baseline Attitude Non-Linearity & Ceiling Effect", fontsize=11.5)

    plt.tight_layout()
    fig.savefig("outputs/figures/fig4_baseline_ceiling_ancova.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\nSuccessfully generated 4 publication-grade figures in outputs/figures/:")
    for p in sorted(Path("outputs/figures").glob("*.png")):
        print(" -", p)


if __name__ == "__main__":
    run_bayesian_analysis()
