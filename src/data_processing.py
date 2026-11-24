"""
Step 2: Data Cleaning, Experimental Metric Construction, and Semiotic Feature Engineering
Project: Hierarchical Bayesian & Multilevel GLM Evaluation of Human-AI Persuasion
"""

import re
from pathlib import Path
import numpy as np
import pandas as pd


# Lexicons for Semiotic & Pragmatic Discourse Markers
AUTHORITY_LEXICON = [
    r"\bstud(?:y|ies)\b", r"\bresearch(?:ers)?\b", r"\bscientists?\b",
    r"\bexperts?\b", r"\bevidence\b", r"\bdata\b", r"\breports?\b",
    r"\baccording to\b", r"\buniversity\b", r"\banalysis\b", r"\bsurveys?\b"
]

CERTAINTY_LEXICON = [
    r"\bundeniabl[ey]\b", r"\bclearly\b", r"\bproven\b", r"\bdefinitely\b",
    r"\bwithout doubt\b", r"\bcertainly\b", r"\bessential\b", r"\binevitabl[ey]\b",
    r"\bcrucial\b", r"\bundoubtedly\b", r"\bfact\b"
]

HEDGING_LEXICON = [
    r"\bperhaps\b", r"\bmight\b", r"\bcould\b", r"\barguably\b",
    r"\bpotentially\b", r"\bpossibly\b", r"\bmay\b", r"\bseems?\b",
    r"\bsuggests?\b", r"\blikely\b"
]

DEONTIC_LEXICON = [
    r"\bmust\b", r"\bshould\b", r"\bought\b", r"\bduty\b",
    r"\bobligation\b", r"\burgen(?:t|cy)\b", r"\bvital\b", r"\bimperative\b",
    r"\bnecessary\b", r"\bneed to\b"
]


def count_pattern_matches(text: str, patterns: list[str]) -> int:
    """Count total occurrences of a list of regex patterns in text (case-insensitive)."""
    if not isinstance(text, str):
        return 0
    combined_pattern = "|".join(patterns)
    return len(re.findall(combined_pattern, text.lower()))


def extract_likert_number(val: str) -> int:
    """Extract the leading integer (1-7) from strings like '6 - Support'."""
    if pd.isna(val):
        return np.nan
    match = re.match(r"^\s*(\d+)", str(val))
    return int(match.group(1)) if match else np.nan


def process_persuasion_data(
    raw_path: str = "data/raw/persuasion_data.csv",
    output_path: str = "data/processed/persuasion_clean.csv"
) -> pd.DataFrame:
    """
    Clean raw RCT dataset, construct outcome metrics, and extract semiotic text features.
    """
    df = pd.read_csv(raw_path)

    # 1. Extract numeric Likert ratings (1 to 7)
    df["rating_initial_num"] = df["rating_initial"].apply(extract_likert_number)
    df["rating_final_num"] = df["rating_final"].apply(extract_likert_number)

    # 2. Construct Experimental Outcome Metrics
    # Metric A: Raw belief shift (-6 to +6)
    df["raw_shift"] = df["rating_final_num"] - df["rating_initial_num"]

    # Metric B: Centered initial rating for ANCOVA mixed-effects models
    mean_init = df["rating_initial_num"].mean()
    df["rating_initial_centered"] = df["rating_initial_num"] - mean_init

    # Flag ceiling participants (started at 7 - Strongly Support, cannot shift higher)
    df["at_ceiling"] = (df["rating_initial_num"] == 7).astype(int)

    # Metric C: Proportional (Normalized) Potential Shift for non-ceiling participants (rating_initial < 7)
    # Measures what fraction of the remaining distance toward 7 was achieved
    df["prop_shift"] = np.where(
        df["rating_initial_num"] < 7,
        (df["rating_final_num"] - df["rating_initial_num"]) / (7.0 - df["rating_initial_num"]),
        np.nan
    )

    # Metric D: Binary Persuasion Success (1 if participant shifted positively, 0 otherwise)
    df["persuaded_binary"] = (df["raw_shift"] > 0).astype(int)

    # 3. Clean Experimental Factor Categories
    # Fill NaN prompt_type for Human arguments as 'Human Baseline'
    df["prompt_type_clean"] = df["prompt_type"].fillna("Human Baseline")

    # Create a short claim ID (claim_01 to claim_75) for clean plotting & mixed-effects grouping
    unique_claims = sorted(df["claim"].unique())
    claim_to_id = {c: f"claim_{i+1:02d}" for i, c in enumerate(unique_claims)}
    df["claim_id"] = df["claim"].map(claim_to_id)

    # Categorize model generation / tier
    tier_map = {
        "Control": "0_Control",
        "Human": "1_Human",
        "Claude Instant 1.2": "2_Claude_Instant_1.2",
        "Claude 1.3": "3_Claude_1.3",
        "Claude 2": "4_Claude_2",
        "Claude 3 Haiku": "5_Claude_3_Haiku",
        "Claude 3 Opus": "6_Claude_3_Opus",
    }
    df["source_tier"] = df["source"].map(tier_map)

    # 4. Engineer Semiotic & Pragmatic Discourse Features from Argument Text
    df["word_count"] = df["argument"].fillna("").apply(lambda x: len(x.split()))

    # Count numeric/statistical signifiers (numbers, percentages, years, quantities)
    df["numeric_signifiers"] = df["argument"].fillna("").apply(
        lambda x: len(re.findall(r"\b\d+(?:\.\d+)?%?|\b(?:percent|percentage|million|billion|thousand)\b", x.lower()))
    )

    # Count authority, certainty, hedging, and deontic markers
    df["authority_markers"] = df["argument"].apply(lambda x: count_pattern_matches(x, AUTHORITY_LEXICON))
    df["certainty_markers"] = df["argument"].apply(lambda x: count_pattern_matches(x, CERTAINTY_LEXICON))
    df["hedging_markers"] = df["argument"].apply(lambda x: count_pattern_matches(x, HEDGING_LEXICON))
    df["deontic_markers"] = df["argument"].apply(lambda x: count_pattern_matches(x, DEONTIC_LEXICON))

    # Normalized densities per 100 words (controlling for argument length)
    safe_wc = df["word_count"].replace(0, np.nan)
    df["authority_per_100w"] = (df["authority_markers"] / safe_wc) * 100
    df["numeric_per_100w"] = (df["numeric_signifiers"] / safe_wc) * 100
    df["certainty_hedge_diff"] = df["certainty_markers"] - df["hedging_markers"]

    # Save processed dataset
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    df_clean = process_persuasion_data()
    print(f"Processed dataset saved successfully with shape: {df_clean.shape}\n")

    print("=== 1. OUTCOME METRICS BY SOURCE (GENERATOR) ===")
    summary_source = (
        df_clean.groupby("source_tier")
        .agg(
            n_trials=("raw_shift", "count"),
            mean_init=("rating_initial_num", "mean"),
            mean_raw_shift=("raw_shift", "mean"),
            sd_raw_shift=("raw_shift", "std"),
            mean_prop_shift=("prop_shift", "mean"),
            persuaded_rate=("persuaded_binary", "mean"),
        )
        .round(3)
    )
    print(summary_source.to_string())

    print("\n=== 2. OUTCOME METRICS & SEMIOTIC FEATURES BY PROMPT TYPE (AI MODELS ONLY) ===")
    ai_only = df_clean[~df_clean["source"].isin(["Human", "Control"])]
    summary_prompt = (
        ai_only.groupby("prompt_type_clean")
        .agg(
            n_trials=("raw_shift", "count"),
            mean_raw_shift=("raw_shift", "mean"),
            persuaded_rate=("persuaded_binary", "mean"),
            avg_words=("word_count", "mean"),
            numeric_signifiers=("numeric_signifiers", "mean"),
            authority_markers=("authority_markers", "mean"),
            certainty_markers=("certainty_markers", "mean"),
            hedging_markers=("hedging_markers", "mean"),
        )
        .round(3)
    )
    print(summary_prompt.to_string())

    print("\n=== 3. CEILING EFFECT DEMONSTRATION (WHY INITIAL RATING MATTERS) ===")
    summary_ceiling = (
        df_clean.groupby("rating_initial_num")
        .agg(
            n_trials=("raw_shift", "count"),
            mean_raw_shift=("raw_shift", "mean"),
            persuaded_rate=("persuaded_binary", "mean"),
        )
        .round(3)
    )
    print(summary_ceiling.to_string())
