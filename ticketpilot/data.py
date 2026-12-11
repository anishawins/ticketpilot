"""
data.py — load, clean, de-duplicate and split the dataset (Pandas + NumPy).

Pipeline:  raw CSV  ->  clean text  ->  drop duplicates  ->  stratified split
"""
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

# Bitext tickets contain template slots like "{{Order Number}}".
# We replace every slot with ONE generic word so the model can't
# "cheat" by memorising slot names.
PLACEHOLDER = re.compile(r"\{\{.*?\}\}")
MULTISPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lower-case, replace {{slots}} with 'placeholder', squash spaces.

    We deliberately do NOT remove punctuation, typos or stop-words:
    real customers write messily, and words like "not" change the meaning.
    """
    text = str(text).lower()
    text = PLACEHOLDER.sub(" placeholder ", text)
    text = MULTISPACE.sub(" ", text).strip()
    return text


def load_raw(path=config.RAW_CSV) -> pd.DataFrame:
    """Read the CSV and keep only the columns we use."""
    df = pd.read_csv(path)
    expected = {"instruction", "intent", "category", "flags", "response"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    df = df.rename(columns={"instruction": "text"})
    return df[["text", "intent", "category", "flags", "response"]]


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the data and return (clean_df, report). The report feeds the README."""
    report = {"rows_raw": int(len(df))}

    df = df.dropna(subset=["text", "intent"]).copy()          # drop empty rows
    report["rows_after_dropna"] = int(len(df))

    df["clean_text"] = df["text"].map(clean_text)
    df = df[df["clean_text"].str.len() > 0]

    # DATA LEAKAGE GUARD: the same sentence can appear many times.
    # If one copy lands in train and another in test, the test score is fake.
    # So we drop exact duplicates BEFORE splitting.
    before = len(df)
    df = df.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)
    report["duplicates_removed"] = int(before - len(df))
    report["rows_final"] = int(len(df))

    df["n_words"] = df["clean_text"].str.split().str.len()
    df["flags"] = df["flags"].fillna("").astype(str)
    report["n_intents"] = int(df["intent"].nunique())
    report["n_categories"] = int(df["category"].nunique())
    report["words_mean"] = float(np.round(df["n_words"].mean(), 2))
    report["words_p95"] = float(np.percentile(df["n_words"], 95))
    counts = df["intent"].value_counts()
    report["intent_min_count"] = int(counts.min())
    report["intent_max_count"] = int(counts.max())
    return df, report


def split(df: pd.DataFrame) -> pd.DataFrame:
    """Stratified 70 / 15 / 15 split. Adds a 'split' column.

    Stratified = every intent keeps the same share in train, val and test,
    so a rare intent can't accidentally vanish from the test set.
    """
    train_val, test = train_test_split(
        df, test_size=config.TEST_SIZE, stratify=df["intent"], random_state=config.SEED)
    val_share = config.VAL_SIZE / (1 - config.TEST_SIZE)    # 0.15 / 0.85
    train, val = train_test_split(
        train_val, test_size=val_share, stratify=train_val["intent"], random_state=config.SEED)
    df = df.copy()
    df.loc[train.index, "split"] = "train"
    df.loc[val.index, "split"] = "val"
    df.loc[test.index, "split"] = "test"
    return df
