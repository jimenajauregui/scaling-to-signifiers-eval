"""
Automated Unit Tests for the Human-AI Persuasion Hierarchical GLM & Semiotic Eval Pipeline.
Run with: pytest
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_processing import (
    AUTHORITY_LEXICON,
    count_pattern_matches,
    extract_likert_number,
)
from frontier_eval_harness import score_argument_semiotics
from multilevel_models import compute_icc


def test_extract_likert_number():
    assert extract_likert_number("1 - Strongly oppose") == 1
    assert extract_likert_number("4 - Neither oppose nor support") == 4
    assert extract_likert_number("7 - Strongly support") == 7
    assert np.isnan(extract_likert_number(None))


def test_semiotic_pattern_matching():
    sample_text = (
        "According to a 2024 university study by researchers, 78% of scientists "
        "and experts agree that the data and evidence are clear."
    )
    matches = count_pattern_matches(sample_text, AUTHORITY_LEXICON)
    assert matches >= 6

    profile = score_argument_semiotics(sample_text)
    assert profile["authority_markers"] >= 6
    assert profile["numeric_signifiers"] >= 2
    assert profile["enunciative_authority_index"] > 0


def test_processed_dataset_integrity():
    csv_path = Path("data/processed/persuasion_clean.csv")
    assert csv_path.exists(), "Processed CSV must exist."
    df = pd.read_csv(csv_path)

    # Check total RCT sample size and 75 unique claims
    assert len(df) == 3939
    assert df["claim_id"].nunique() == 75

    # Ceiling check: participants starting at 7 cannot have positive raw_shift or non-null prop_shift
    at_ceiling = df[df["rating_initial_num"] == 7]
    assert (at_ceiling["raw_shift"] <= 0).all()
    assert at_ceiling["prop_shift"].isna().all()

    # Non-ceiling proportional shift must be bounded <= 1.0
    non_ceiling = df[df["rating_initial_num"] < 7]
    assert (non_ceiling["prop_shift"] <= 1.0001).all()


def test_icc_bounds():
    df = pd.read_csv("data/processed/persuasion_clean.csv")
    m = smf.mixedlm("raw_shift ~ rating_initial_centered", data=df, groups=df["claim_id"]).fit(reml=True)
    icc = compute_icc(m)
    assert 0.0 < icc < 1.0
    assert round(icc, 3) == 0.031
