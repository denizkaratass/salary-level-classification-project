"""Loading, cleaning and feature engineering for the Stack Overflow 2024 data."""

import numpy as np
import pandas as pd

from src import config as cfg

# ------------------------------------------------------------ value mappings
# long survey answers -> short readable labels (None = treated as missing)
VALUE_MAPS = {
    "dev_status": {
        "I am a developer by profession": "Professional developer",
        "I am not primarily a developer, but I write code sometimes as part "
        "of my work/studies": "Codes as part of job",
    },
    "age_group": {
        "Under 18 years old": "Under 18",
        "18-24 years old": "18-24",
        "25-34 years old": "25-34",
        "35-44 years old": "35-44",
        "45-54 years old": "45-54",
        "55-64 years old": "55-64",
        "65 years or older": "65+",
        "Prefer not to say": None,
    },
    "work_mode": {
        "Remote": "Remote",
        "In-person": "In-person",
        "Hybrid (some remote, some in-person)": "Hybrid",
    },
    "purchase_influence": {
        "I have little or no influence": "Little or none",
        "I have some influence": "Some",
        "I have a great deal of influence": "Great deal",
    },
    "so_visit_freq": {
        "Less than once per month or monthly": "Monthly or less",
        "A few times per month or weekly": "Few times per month",
        "A few times per week": "Few times per week",
        "Daily or almost daily": "Daily",
        "Multiple times per day": "Multiple times per day",
    },
    "time_searching_daily": {
        "Less than 15 minutes a day": "<15 min",
        "15-30 minutes a day": "15-30 min",
        "30-60 minutes a day": "30-60 min",
        "60-120 minutes a day": "60-120 min",
        "Over 120 minutes a day": ">120 min",
    },
    "uses_ai_tools": {
        "Yes": "Yes",
        "No, and I don't plan to": "No",
        "No, but I plan to soon": "Planning to",
    },
    "has_so_account": {
        "Yes": "Yes",
        "No": "No",
        "Not sure/can't remember": "Not sure",
    },
    "cloud_setup": {
        "Cloud only (single or multi-cloud)": "Cloud only",
        "Hybrid (on-prem and cloud)": "Hybrid",
        "On-prem": "On-prem",
    },
}

# answers matched by their beginning (they contain long / odd characters)
PREFIX_MAPS = {
    "education_level": {
        "Primary": "Primary school",
        "Secondary": "Secondary school",
        "Some college": "Some college",
        "Associate": "Associate degree",
        "Bachelor": "Bachelor's degree",
        "Master": "Master's degree",
        "Professional degree": "Doctoral/professional degree",
        "Something else": None,
    },
    "company_size": {
        "Just me": "Freelancer (1)",
        "2 to 9": "2-9",
        "10 to 19": "10-19",
        "20 to 99": "20-99",
        "100 to 499": "100-499",
        "500 to 999": "500-999",
        "1,000 to 4,999": "1,000-4,999",
        "5,000 to 9,999": "5,000-9,999",
        "10,000 or more": "10,000+",
        "I don": None,  # "I don't know"
    },
}

COUNTRY_SHORT = {
    "United States of America": "USA",
    "United Kingdom of Great Britain and Northern Ireland": "UK",
    "Russian Federation": "Russia",
    "Iran, Islamic Republic of...": "Iran",
}

# upper bound of each age group (used for plausibility checks)
AGE_UPPER = {
    "Under 18": 17,
    "18-24": 24,
    "25-34": 34,
    "35-44": 44,
    "45-54": 54,
    "55-64": 64,
    "65+": 100,
}


# ------------------------------------------------------------ loading
def load_raw() -> pd.DataFrame:
    """Read the raw survey file."""
    return pd.read_csv(cfg.RAW_FILE, low_memory=False)


def select_and_rename(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep the selected columns plus the salary, with English names."""
    cols = list(cfg.RENAME_MAP) + [cfg.TARGET_RAW]
    return raw[cols].rename(columns=cfg.RENAME_MAP)


def filter_salary(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows without salary and implausible salaries (< 1k or > 1M USD)."""
    s = df[cfg.TARGET_RAW]
    keep = s.between(cfg.SALARY_MIN, cfg.SALARY_MAX)
    return df.loc[keep].reset_index(drop=True)


# ------------------------------------------------------------ cleaning
def _years_to_number(s: pd.Series) -> pd.Series:
    s = s.replace({"Less than 1 year": "0.5", "More than 50 years": "51"})
    return pd.to_numeric(s, errors="coerce")


def _map_prefix(s: pd.Series, mapping: dict) -> pd.Series:
    def convert(value):
        if pd.isna(value):
            return np.nan
        for prefix, label in mapping.items():
            if str(value).startswith(prefix):
                return np.nan if label is None else label
        return np.nan

    mapped = s.map(convert)
    return mapped.where(mapped.notna(), np.nan)


def _employment(value) -> str:
    if pd.isna(value):
        return np.nan
    full_time = "Employed, full-time" in value
    freelance = "Independent contractor" in value
    if full_time and freelance:
        return "Full-time + freelance"
    if full_time:
        return "Full-time"
    if freelance:
        return "Freelancer"
    if "Employed, part-time" in value:
        return "Part-time"
    return "Other"


def clean_values(df: pd.DataFrame) -> pd.DataFrame:
    """Shorten answers, convert years to numbers, derive count features."""
    df = df.copy()
    for col, mapping in VALUE_MAPS.items():
        mapped = df[col].map(lambda v, m=mapping: m.get(v, np.nan))
        df[col] = mapped.where(mapped.notna(), np.nan)  # None -> NaN
    for col, mapping in PREFIX_MAPS.items():
        df[col] = _map_prefix(df[col], mapping)

    df["employment_type"] = df["employment_type"].map(_employment)
    df["country"] = df["country"].replace(COUNTRY_SHORT)
    # "Developer, back-end" -> "Back-end developer"
    df["dev_role"] = df["dev_role"].str.replace(
        "Other (please specify):", "Other", regex=False
    )
    is_dev = df["dev_role"].str.startswith("Developer, ", na=False)
    df.loc[is_dev, "dev_role"] = (
        df.loc[is_dev, "dev_role"].str[len("Developer, ") :].str.capitalize()
        + " developer"
    )
    df["industry"] = df["industry"].replace({"Other:": "Other"})

    for col in ["years_coding", "years_coding_pro"]:
        df[col] = _years_to_number(df[col])

    # multi-select -> counts (NaN stays NaN: question not answered)
    for src_col, new_col in cfg.MULTI_SELECT_COUNTS.items():
        df[new_col] = df[src_col].str.split(";").str.len()
    # top languages -> binary flags
    langs = df["languages"].str.split(";")
    for lang, new_col in cfg.TOP_LANGUAGES.items():
        flag = langs.map(lambda x, la=lang: np.nan if x is np.nan else la in x)
        df[new_col] = flag.astype(float)
    return df.drop(columns=list(cfg.MULTI_SELECT_COUNTS))


def find_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Boolean table of logically impossible values (one column per rule)."""
    age_max = df["age_group"].map(AGE_UPPER)
    return pd.DataFrame(
        {
            # professional coding years cannot exceed total coding years
            "pro_years_gt_total_years": (df["years_coding_pro"] > df["years_coding"]),
            # nobody starts coding before age 5
            "coding_years_vs_age": df["years_coding"] > (age_max - 5),
            # nobody starts working before age 14
            "work_years_vs_age": df["work_experience_years"] > (age_max - 14),
        }
    )


def fix_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Set impossible values to NaN (rows are kept; MVI fills them later)."""
    df = df.copy()
    flags = find_anomalies(df)
    df.loc[flags["pro_years_gt_total_years"], "years_coding_pro"] = np.nan
    df.loc[flags["coding_years_vs_age"], "years_coding"] = np.nan
    df.loc[flags["work_years_vs_age"], "work_experience_years"] = np.nan
    return df


def build_clean_dataset() -> pd.DataFrame:
    """Full cleaning pipeline used by every notebook."""
    df = select_and_rename(load_raw())
    df = filter_salary(df)
    df = clean_values(df)
    df = df.drop_duplicates().reset_index(drop=True)
    df = fix_anomalies(df)
    return df[cfg.FEATURES + [cfg.TARGET_RAW]]


# ------------------------------------------------------------ train-only steps
def salary_thresholds(train_salary: pd.Series) -> tuple:
    """Class boundaries from TRAIN salaries only (avoids leakage)."""
    low, high = train_salary.quantile(list(cfg.CLASS_QUANTILES))
    return float(low), float(high)


def salary_to_class(salary: pd.Series, thresholds: tuple) -> pd.Series:
    """0 = Low, 1 = Medium, 2 = High."""
    low, high = thresholds
    return pd.Series(
        np.select([salary < low, salary < high], [0, 1], default=2),
        index=salary.index,
        name=cfg.TARGET,
    )


def group_rare_levels(train, test, col, top_n):
    """Keep the top_n most frequent TRAIN levels, the rest becomes 'Other'."""
    keep = train[col].value_counts().nlargest(top_n).index
    train, test = train.copy(), test.copy()
    for frame in (train, test):
        mask = frame[col].notna() & ~frame[col].isin(keep)
        frame.loc[mask, col] = "Other"
    return train, test
