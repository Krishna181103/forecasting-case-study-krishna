# Push Instructions

Use these steps if pushing manually from your computer.

## Option 1: Git Command Line

Open terminal in this folder:

```bash
cd "C:\Users\krish\OneDrive\Desktop\forecastingcasestudy"
```

Then run:

```bash
git init
git branch -M main
git remote add origin https://github.com/Krishna181103/forecasting-case-study-krishna.git
git add .
git commit -m "Add forecasting case study project"
git push -u origin main
```

## Option 2: GitHub Website Upload

1. Open `https://github.com/Krishna181103/forecasting-case-study-krishna`.
2. Click **uploading an existing file**.
3. Upload the project files, excluding:
   - `__pycache__/`
   - `*.pyc`
   - `.ipynb_checkpoints/`
   - `.env`
   - `venv/`
   - `.venv/`
4. Commit the upload with message:

```text
Add forecasting case study project
```

## Verify After Upload

The repository should include:

- `README.md`
- `requirements.txt`
- `app.py`
- `run_full_pipeline.py`
- `prototype_forecasting.py`
- `multi_file_data_loader.py`
- `microgcc_forecasting_case_study_krishna.ipynb`
- `future_8week_forecasts.csv`
- `validation_metrics_by_state_model.csv`
- `best_model_summary.csv`
