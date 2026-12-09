"""Project-wide settings: paths, random seed, selected columns and mappings."""

from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

RAW_FILE = DATA_RAW / "survey_results_public.csv"
SCHEMA_FILE = DATA_RAW / "survey_results_schema.csv"

# ---------------------------------------------------------------- general
RANDOM_SEED = 42
TEST_SIZE = 0.20

# ---------------------------------------------------------------- target
TARGET_RAW = "ConvertedCompYearly"  # yearly salary converted to USD
TARGET = "salary_level"
CLASS_NAMES = ["Low", "Medium", "High"]
SALARY_MIN, SALARY_MAX = 1_000, 1_000_000  # implausible salaries outside
# Class boundaries are percentiles of the TRAIN salary distribution:
# Low < P40 <= Medium < P85 <= High  (High = top 15 %, the minority class)
CLASS_QUANTILES = (0.40, 0.85)

# Columns that leak the target and must never be used as features
LEAKAGE_COLUMNS = ["CompTotal", "Currency", TARGET_RAW]

# ---------------------------------------------------------------- features
# original survey column -> readable English name
RENAME_MAP = {
    "MainBranch": "dev_status",
    "Age": "age_group",
    "Employment": "employment_type",
    "RemoteWork": "work_mode",
    "EdLevel": "education_level",
    "YearsCode": "years_coding",
    "YearsCodePro": "years_coding_pro",
    "WorkExp": "work_experience_years",
    "DevType": "dev_role",
    "OrgSize": "company_size",
    "PurchaseInfluence": "purchase_influence",
    "Country": "country",
    "Industry": "industry",
    "ICorPM": "ic_or_manager",
    "AISelect": "uses_ai_tools",
    "AISent": "ai_sentiment",
    "SOVisitFreq": "so_visit_freq",
    "SOAccount": "has_so_account",
    "SOComm": "so_community_member",
    "JobSat": "job_satisfaction",
    "TimeSearching": "time_searching_daily",
    "ProfessionalCloud": "cloud_setup",
    "LanguageHaveWorkedWith": "languages",
    "DatabaseHaveWorkedWith": "databases",
    "PlatformHaveWorkedWith": "cloud_platforms",
    "WebframeHaveWorkedWith": "web_frameworks",
}

# multi-select columns ("Python;SQL;Java") -> count features
MULTI_SELECT_COUNTS = {
    "languages": "n_languages",
    "databases": "n_databases",
    "cloud_platforms": "n_cloud_platforms",
    "web_frameworks": "n_web_frameworks",
}

# most used languages -> one binary flag each
TOP_LANGUAGES = {
    "JavaScript": "lang_javascript",
    "SQL": "lang_sql",
    "HTML/CSS": "lang_html_css",
    "Python": "lang_python",
    "TypeScript": "lang_typescript",
    "Bash/Shell (all shells)": "lang_bash",
    "Java": "lang_java",
    "C#": "lang_csharp",
}

NUMERIC_FEATURES = [
    "years_coding",
    "years_coding_pro",
    "work_experience_years",
    "job_satisfaction",
    "n_languages",
    "n_databases",
    "n_cloud_platforms",
    "n_web_frameworks",
]

BINARY_FEATURES = list(TOP_LANGUAGES.values())

# categorical features with a natural order -> ordinal codes
ORDINAL_FEATURES = {
    "age_group": [
        "Under 18",
        "18-24",
        "25-34",
        "35-44",
        "45-54",
        "55-64",
        "65+",
    ],
    "education_level": [
        "Primary school",
        "Secondary school",
        "Some college",
        "Associate degree",
        "Bachelor's degree",
        "Master's degree",
        "Doctoral/professional degree",
    ],
    "company_size": [
        "Freelancer (1)",
        "2-9",
        "10-19",
        "20-99",
        "100-499",
        "500-999",
        "1,000-4,999",
        "5,000-9,999",
        "10,000+",
    ],
    "purchase_influence": ["Little or none", "Some", "Great deal"],
    "so_visit_freq": [
        "Monthly or less",
        "Few times per month",
        "Few times per week",
        "Daily",
        "Multiple times per day",
    ],
    "time_searching_daily": [
        "<15 min",
        "15-30 min",
        "30-60 min",
        "60-120 min",
        ">120 min",
    ],
    "ai_sentiment": [
        "Very unfavorable",
        "Unfavorable",
        "Unsure",
        "Indifferent",
        "Favorable",
        "Very favorable",
    ],
    "so_community_member": [
        "No, not at all",
        "No, not really",
        "Not sure",
        "Neutral",
        "Yes, somewhat",
        "Yes, definitely",
    ],
}

NOMINAL_FEATURES = [
    "dev_status",
    "employment_type",
    "work_mode",
    "dev_role",
    "country",
    "industry",
    "ic_or_manager",
    "uses_ai_tools",
    "has_so_account",
    "cloud_setup",
]

CATEGORICAL_FEATURES = list(ORDINAL_FEATURES) + NOMINAL_FEATURES
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES + BINARY_FEATURES

# high-cardinality nominal columns: keep the most frequent levels (by TRAIN)
TOP_N_LEVELS = {"country": 40, "dev_role": 15}
