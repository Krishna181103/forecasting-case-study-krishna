import argparse

from prototype_forecasting import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Microgcc forecasting case-study pipeline.")
    parser.add_argument("--dataset", default=None, help="Optional path to the Excel dataset.")
    parser.add_argument(
        "--include-heavy-models",
        action="store_true",
        help="Also run Prophet and LSTM for every state. This can take much longer.",
    )
    args = parser.parse_args()

    metrics_df, best_df, forecast_df = run_pipeline(args.dataset, include_heavy_models=args.include_heavy_models)
    print("Pipeline completed.")
    print(f"Validation metric rows: {len(metrics_df)}")
    print(f"Best-model rows: {len(best_df)}")
    print(f"Forecast rows: {len(forecast_df)}")
    print("Outputs written to: outputs/")


if __name__ == "__main__":
    main()
