from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
LOCAL_DATASET = PROJECT_DIR / "Forecasting Case- Study krishna.xlsx"
DESKTOP_DATASET = PROJECT_DIR.parent / "Forecasting Case- Study srivalli .xlsx"
DEFAULT_DATASET = LOCAL_DATASET if LOCAL_DATASET.exists() else DESKTOP_DATASET


def load_sales_data(path: str | Path = DEFAULT_DATASET) -> pd.DataFrame:
    """Load the case-study Excel file and standardize the raw columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_excel(path, sheet_name=0)
    df.columns = df.columns.str.strip()

    expected = {"State", "Date", "Total", "Category"}
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")

    df["State"] = df["State"].astype(str).str.strip()
    df["Category"] = df["Category"].astype(str).str.strip()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)
    df["Total"] = pd.to_numeric(df["Total"], errors="coerce")
    df = df.dropna(subset=["State", "Date", "Total"]).reset_index(drop=True)
    return df


def build_weekly_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Convert irregular dates into a complete weekly state-level panel."""
    data = df.copy()
    data["Week"] = data["Date"].dt.to_period("W-SUN").dt.end_time.dt.normalize()

    weekly = (
        data.groupby(["State", "Category", "Week"], as_index=False)["Total"]
        .sum()
        .sort_values(["State", "Week"])
    )
    full_weeks = pd.date_range(weekly["Week"].min(), weekly["Week"].max(), freq="W-SUN")

    parts = []
    for state, state_df in weekly.groupby("State"):
        state_df = state_df.set_index("Week").reindex(full_weeks)
        state_df["State"] = state
        state_df["Category"] = state_df["Category"].ffill().bfill()
        state_df["Total"] = state_df["Total"].interpolate("linear").ffill().bfill()
        state_df.index.name = "Week"
        parts.append(state_df.reset_index())

    return pd.concat(parts, ignore_index=True).sort_values(["State", "Week"]).reset_index(drop=True)
