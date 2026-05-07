from pathlib import Path
import csv

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
FORECAST_FILE = OUTPUT_DIR / "future_8week_forecasts.csv"
BEST_MODEL_FILE = OUTPUT_DIR / "best_model_summary.csv"
ROOT_FORECAST_FILE = PROJECT_DIR / "future_8week_forecasts.csv"
ROOT_BEST_MODEL_FILE = PROJECT_DIR / "best_model_summary.csv"

app = FastAPI(
    title="State Sales Forecast API",
    version="1.1.0",
    description=(
        "Production-style API for 8-week state-level sales forecasts. "
        "Predictions are precomputed from the forecasting pipeline and served as JSON."
    ),
    openapi_tags=[
        {"name": "System", "description": "Health check and API status endpoints."},
        {"name": "Forecast", "description": "State list and 8-week forecast endpoints."},
    ],
)


def read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


@app.get("/", include_in_schema=False)
def docs_redirect():
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["System"])
def health_check():
    return {"status": "ok", "message": "Forecasting API is running"}


@app.get("/states", tags=["Forecast"])
def list_states():
    forecast_file = FORECAST_FILE if FORECAST_FILE.exists() else ROOT_FORECAST_FILE
    if not forecast_file.exists():
        raise HTTPException(status_code=404, detail="Run run_full_pipeline.py first.")
    forecasts = read_csv_rows(forecast_file)
    states = sorted({row["State"] for row in forecasts})
    return {"states": states}


@app.get("/forecast/{state}", tags=["Forecast"])
def get_forecast(state: str):
    forecast_file = FORECAST_FILE if FORECAST_FILE.exists() else ROOT_FORECAST_FILE
    best_model_file = BEST_MODEL_FILE if BEST_MODEL_FILE.exists() else ROOT_BEST_MODEL_FILE
    if not forecast_file.exists():
        raise HTTPException(status_code=404, detail="Run run_full_pipeline.py first.")

    forecasts = read_csv_rows(forecast_file)
    best_models = read_csv_rows(best_model_file) if best_model_file.exists() else []
    state_forecast = [row for row in forecasts if row["State"].lower() == state.lower()]
    if not state_forecast:
        raise HTTPException(status_code=404, detail=f"No forecast found for state: {state}")

    selected_model = None
    for row in best_models:
        if row["State"].lower() == state.lower():
            selected_model = row.get("Model")
            break

    return {
        "state": state_forecast[0]["State"],
        "selected_model": selected_model,
        "horizon_weeks": len(state_forecast),
        "forecast": sorted(state_forecast, key=lambda row: row["Forecast_Week"]),
    }
