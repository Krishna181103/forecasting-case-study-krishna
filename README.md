# Microgcc Forecasting Case Study - Krishna

This folder contains a complete forecasting project pipeline for the Microgcc Data Science Apprenticeship case study.

## Files

- `microgcc_forecasting_case_study_krishna.ipynb` - notebook with full explanation and line-by-line comments.
- `multi_file_data_loader.py` - Excel loader and weekly panel builder.
- `prototype_forecasting.py` - feature engineering, models, validation, model selection, and forecasting logic.
- `run_full_pipeline.py` - command-line entry point to run the project.
- `app.py` - FastAPI service for serving forecasts.
- `requirements.txt` - standard Python package list for GitHub/recruiter setup.
- `requirements_krishna.txt` - duplicate package list with candidate name.
- `Case - Study - Forecasting krishna.pdf` - case-study document.
- `Forecasting Case- Study krishna.xlsx` - dataset used by the pipeline.
- `validation_metrics_by_state_model.csv` - validation metrics by state and model.
- `best_model_summary.csv` - selected best model per state.
- `future_8week_forecasts.csv` - final next 8-week forecasts.
- `outputs/` - duplicate generated artifacts plus registry files.

## Run Pipeline

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the forecasting pipeline:

```bash
python run_full_pipeline.py
```

The default run compares SARIMA and XGBoost for every state so artifacts are generated quickly. To run Prophet and LSTM for every state too:

```bash
python run_full_pipeline.py --include-heavy-models
```

## Run API

```bash
python -m uvicorn app:app --reload
```

Then open:

- `http://127.0.0.1:8000/docs`
- `http://127.0.0.1:8000/health`
- `http://127.0.0.1:8000/states`
- `http://127.0.0.1:8000/forecast/California`

## Approach

The pipeline converts irregular source dates into weekly state-level series, fills missing weekly values, creates lag and rolling features, uses a leakage-safe time-series validation split, compares models by MAPE, selects the best model per state, and forecasts the next 8 weeks.

## Push to GitHub

Repository:

```text
https://github.com/Krishna181103/forecasting-case-study-krishna.git
```

If Git is installed locally:

```bash
git init
git branch -M main
git remote add origin https://github.com/Krishna181103/forecasting-case-study-krishna.git
git add .
git commit -m "Add forecasting case study project"
git push -u origin main
```

Do not upload `__pycache__`, `.pyc`, `.env`, or virtual environment folders.
