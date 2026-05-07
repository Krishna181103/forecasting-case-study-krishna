from __future__ import annotations

import json
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

from multi_file_data_loader import build_weekly_panel, load_sales_data


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
FORECAST_HORIZON = 8
VALIDATION_WEEKS = 8
RANDOM_STATE = 42

FEATURE_COLUMNS = [
    "lag_1",
    "lag_7",
    "lag_30",
    "rolling_mean_4",
    "rolling_mean_8",
    "rolling_std_4",
    "rolling_std_8",
    "weekofyear",
    "month",
    "quarter",
    "year",
    "dayofweek",
    "holiday_flag",
]


def add_time_series_features(input_df: pd.DataFrame) -> pd.DataFrame:
    """Create lag, rolling, calendar, and holiday features without leakage."""
    data = input_df.copy().sort_values(["State", "Week"])
    data["lag_1"] = data.groupby("State")["Total"].shift(1)
    data["lag_7"] = data.groupby("State")["Total"].shift(7)
    data["lag_30"] = data.groupby("State")["Total"].shift(30)
    data["rolling_mean_4"] = data.groupby("State")["Total"].transform(lambda s: s.shift(1).rolling(4).mean())
    data["rolling_mean_8"] = data.groupby("State")["Total"].transform(lambda s: s.shift(1).rolling(8).mean())
    data["rolling_std_4"] = data.groupby("State")["Total"].transform(lambda s: s.shift(1).rolling(4).std())
    data["rolling_std_8"] = data.groupby("State")["Total"].transform(lambda s: s.shift(1).rolling(8).std())
    data["weekofyear"] = data["Week"].dt.isocalendar().week.astype(int)
    data["month"] = data["Week"].dt.month
    data["quarter"] = data["Week"].dt.quarter
    data["year"] = data["Week"].dt.year
    data["dayofweek"] = data["Week"].dt.dayofweek

    us_holidays = holidays.US(years=range(data["year"].min(), data["year"].max() + 2))
    data["holiday_flag"] = data["Week"].apply(
        lambda week: int(any((week - pd.Timedelta(days=i)).date() in us_holidays for i in range(7)))
    )
    return data


def train_validation_split(state_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    state_df = state_df.sort_values("Week").reset_index(drop=True)
    return state_df.iloc[:-VALIDATION_WEEKS].copy(), state_df.tail(VALIDATION_WEEKS).copy()


def mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.where(y_true == 0, 1e-8, y_true)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)


def evaluate(y_true, y_pred) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": mape(y_true, y_pred),
    }


def predict_sarima(train_df: pd.DataFrame, steps: int) -> np.ndarray:
    y_train = train_df.set_index("Week")["Total"].asfreq("W-SUN")
    model = SARIMAX(
        y_train,
        order=(1, 1, 1),
        seasonal_order=(0, 1, 1, 52),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False, maxiter=60)
    return np.maximum(fitted.forecast(steps=steps).to_numpy(), 0)


def predict_prophet(train_df: pd.DataFrame, future_weeks: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    model_df = train_df[["Week", "Total"]].rename(columns={"Week": "ds", "Total": "y"})
    model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    model.add_country_holidays(country_name="US")
    model.fit(model_df)
    future = pd.DataFrame({"ds": future_weeks})
    return np.maximum(model.predict(future)["yhat"].to_numpy(), 0)


def xgboost_model() -> XGBRegressor:
    return XGBRegressor(
        n_estimators=120,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
    )


def predict_xgboost(train_df: pd.DataFrame, valid_df: pd.DataFrame) -> np.ndarray:
    train_ready = train_df.dropna(subset=FEATURE_COLUMNS)
    model = xgboost_model()
    model.fit(train_ready[FEATURE_COLUMNS], train_ready["Total"])
    return np.maximum(model.predict(valid_df[FEATURE_COLUMNS]), 0)


def make_lstm_sequences(values: np.ndarray, lookback: int = 12) -> tuple[np.ndarray, np.ndarray]:
    x_values, y_values = [], []
    for i in range(lookback, len(values)):
        x_values.append(values[i - lookback : i])
        y_values.append(values[i])
    return np.array(x_values), np.array(y_values)


def predict_lstm(train_df: pd.DataFrame, steps: int, lookback: int = 12, epochs: int = 12) -> np.ndarray:
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.models import Sequential

    y_train = train_df["Total"].to_numpy().reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(y_train).flatten()
    x_train, y_seq = make_lstm_sequences(scaled, lookback)
    x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))

    model = Sequential([LSTM(32, activation="tanh", input_shape=(lookback, 1)), Dropout(0.1), Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    model.fit(
        x_train,
        y_seq,
        epochs=epochs,
        batch_size=16,
        verbose=0,
        callbacks=[EarlyStopping(monitor="loss", patience=3, restore_best_weights=True)],
    )

    history = list(scaled[-lookback:])
    preds = []
    for _ in range(steps):
        x_input = np.array(history[-lookback:]).reshape((1, lookback, 1))
        next_value = float(model.predict(x_input, verbose=0)[0, 0])
        preds.append(next_value)
        history.append(next_value)
    return np.maximum(scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten(), 0)


def recursive_xgboost_forecast(state_history: pd.DataFrame, future_weeks: pd.DatetimeIndex) -> np.ndarray:
    history_features = add_time_series_features(state_history).dropna(subset=FEATURE_COLUMNS)
    model = xgboost_model()
    model.fit(history_features[FEATURE_COLUMNS], history_features["Total"])

    rolling_history = state_history.copy()
    preds = []
    for week in future_weeks:
        future_row = pd.DataFrame(
            {
                "Week": [week],
                "State": [state_history["State"].iloc[0]],
                "Category": [state_history["Category"].iloc[0]],
                "Total": [np.nan],
            }
        )
        candidate = pd.concat([rolling_history, future_row], ignore_index=True)
        features = add_time_series_features(candidate).tail(1)
        pred = max(float(model.predict(features[FEATURE_COLUMNS])[0]), 0)
        preds.append(pred)
        future_row["Total"] = pred
        rolling_history = pd.concat([rolling_history, future_row], ignore_index=True)
    return np.array(preds)


def run_pipeline(dataset_path: str | Path | None = None, include_heavy_models: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the full project pipeline and write submission artifacts.

    include_heavy_models=False keeps the run fast while still evaluating SARIMA and XGBoost
    for all states. Set it to True to also run Prophet and LSTM for every state.
    """
    OUTPUT_DIR.mkdir(exist_ok=True)
    raw_df = load_sales_data(dataset_path) if dataset_path else load_sales_data()
    weekly_df = build_weekly_panel(raw_df)
    model_df = add_time_series_features(weekly_df).dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)

    metric_rows = []
    validation_rows = []
    models_to_run = ["SARIMA", "XGBoost"] + (["Prophet", "LSTM"] if include_heavy_models else [])

    for state in sorted(model_df["State"].unique()):
        state_data = model_df[model_df["State"] == state].copy()
        train_df, valid_df = train_validation_split(state_data)
        for model_name in models_to_run:
            try:
                if model_name == "SARIMA":
                    preds = predict_sarima(train_df, len(valid_df))
                elif model_name == "Prophet":
                    preds = predict_prophet(train_df, valid_df["Week"])
                elif model_name == "XGBoost":
                    preds = predict_xgboost(train_df, valid_df)
                elif model_name == "LSTM":
                    preds = predict_lstm(train_df, len(valid_df))
                else:
                    raise ValueError(model_name)

                row = evaluate(valid_df["Total"], preds)
                row.update({"State": state, "Model": model_name, "Status": "success"})
                metric_rows.append(row)
                for week, actual, pred in zip(valid_df["Week"], valid_df["Total"], preds):
                    validation_rows.append(
                        {"State": state, "Week": week, "Model": model_name, "Actual": actual, "Predicted": pred}
                    )
            except Exception as exc:
                metric_rows.append(
                    {
                        "State": state,
                        "Model": model_name,
                        "MAE": np.nan,
                        "RMSE": np.nan,
                        "MAPE": np.nan,
                        "Status": f"failed: {type(exc).__name__}: {exc}",
                    }
                )

    metrics_df = pd.DataFrame(metric_rows)
    validation_df = pd.DataFrame(validation_rows)
    successful = metrics_df[metrics_df["Status"] == "success"].copy()
    best_df = successful.sort_values(["State", "MAPE"]).groupby("State", as_index=False).first()

    last_week = weekly_df["Week"].max()
    future_weeks = pd.date_range(last_week + pd.Timedelta(weeks=1), periods=FORECAST_HORIZON, freq="W-SUN")
    forecast_rows = []
    for _, row in best_df.iterrows():
        state = row["State"]
        selected_model = row["Model"]
        state_history = weekly_df[weekly_df["State"] == state].copy().sort_values("Week")

        if selected_model == "SARIMA":
            preds = predict_sarima(state_history, FORECAST_HORIZON)
        elif selected_model == "Prophet":
            preds = predict_prophet(state_history, future_weeks)
        elif selected_model == "LSTM":
            preds = predict_lstm(state_history, FORECAST_HORIZON)
        else:
            preds = recursive_xgboost_forecast(state_history, future_weeks)

        for week, pred in zip(future_weeks, preds):
            forecast_rows.append(
                {
                    "State": state,
                    "Category": state_history["Category"].iloc[0],
                    "Forecast_Week": week.date().isoformat(),
                    "Selected_Model": selected_model,
                    "Forecast_Total": round(float(pred), 2),
                }
            )

    forecast_df = pd.DataFrame(forecast_rows)
    metrics_df.to_csv(OUTPUT_DIR / "validation_metrics_by_state_model.csv", index=False)
    validation_df.to_csv(OUTPUT_DIR / "validation_predictions.csv", index=False)
    best_df.to_csv(OUTPUT_DIR / "best_model_summary.csv", index=False)
    forecast_df.to_csv(OUTPUT_DIR / "future_8week_forecasts.csv", index=False)

    registry = {
        "states": int(weekly_df["State"].nunique()),
        "history_start": str(weekly_df["Week"].min().date()),
        "history_end": str(weekly_df["Week"].max().date()),
        "forecast_horizon_weeks": FORECAST_HORIZON,
        "models_run": models_to_run,
        "heavy_models_enabled": include_heavy_models,
    }
    (OUTPUT_DIR / "model_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return metrics_df, best_df, forecast_df
