"""Final hourly Zone 1 cleaning, stationarity, and ARMA workflow.

Workflow:
1. Average the regular ten-minute data to hourly observations.
2. Take the first difference of log Zone 1 consumption.
3. Remove daily/weekly persistence with a stable seasonal AR prefilter using
   lags 24, 48, ..., 168.
4. Verify the resulting series with ADF, KPSS, its time plot, and ACF.
5. Compare low-order ARMA candidates by BIC and fit the selected ARMA(1,2).
6. Evaluate a leakage-free 168-hour holdout and residual diagnostics.

The fitted model is retained, but the report explicitly flags its significant
long-horizon residual autocorrelation. It is not described as white noise.
"""

from __future__ import annotations

import os
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "powerconsumption.csv"
OUTPUT = ROOT / "output"
OUTPUT.mkdir(parents=True, exist_ok=True)

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "sf2943-matplotlib-cache")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import ConvergenceWarning, InterpolationWarning
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, adfuller, kpss

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=InterpolationWarning)

TARGET = "PowerConsumption_Zone1"
OLD_DERIVED_COLUMN = "PowerConsumption_Zone1_Stationary"
LOG_CHANGE_COLUMN = "Log_Change_Zone1"
STATIONARY_COLUMN = "Stationary_Zone1"
DAILY_PERIOD = 24
SEASONAL_DAYS = 7
HOLDOUT_HOURS = 168
SELECTED_ORDER = (1, 0, 2)
MAX_ORDER = 5
LJUNG_BOX_LAGS = [12, 24, 48, 168]


def load_and_resample() -> pd.DataFrame:
    frame = pd.read_csv(DATA_PATH, parse_dates=["Datetime"])
    if TARGET not in frame:
        raise ValueError(f"Missing target column: {TARGET}")
    frame = frame.sort_values("Datetime").set_index("Datetime")
    if frame.index.duplicated().any() or pd.infer_freq(frame.index) != "10min":
        raise ValueError("Input must be a complete, duplicate-free 10-minute series")

    numeric = frame.select_dtypes(include=[np.number]).drop(
        columns=[OLD_DERIVED_COLUMN], errors="ignore"
    )
    hourly = numeric.resample("1h").mean()
    if hourly.isna().any().any() or pd.infer_freq(hourly.index) != "h":
        raise ValueError("Hourly resampling produced gaps")
    return hourly


def prewhiten(
    hourly_target: pd.Series,
) -> tuple[pd.Series, pd.Series, pd.Series, float, float]:
    """Return log change and stable daily/weekly prewhitening residuals."""
    log_change = np.log(hourly_target).diff()
    regression = pd.DataFrame({"log_change": log_change})
    lag_columns: list[str] = []
    for day in range(1, SEASONAL_DAYS + 1):
        column = f"lag_{day}_day"
        lag_columns.append(column)
        regression[column] = log_change.shift(day * DAILY_PERIOD)
    regression = regression.dropna()

    fitted = OLS(
        regression["log_change"],
        add_constant(regression[lag_columns], has_constant="add"),
    ).fit()
    stationary = pd.Series(np.nan, index=hourly_target.index, dtype=float)
    stationary.loc[regression.index] = fitted.resid
    stationary.name = STATIONARY_COLUMN

    coefficients = fitted.params[lag_columns]
    polynomial = [-value for value in coefficients.iloc[::-1]] + [1.0]
    minimum_root = float(np.min(np.abs(np.roots(polynomial))))
    if minimum_root <= 1.0:
        raise ValueError("Seasonal prewhitening filter is not stable")
    return log_change, stationary, coefficients, float(fitted.params["const"]), minimum_root


def stationarity_metrics(series: pd.Series) -> dict[str, float]:
    values = series.dropna()
    adf_result = adfuller(values, maxlag=24, regression="c", autolag="AIC")
    kpss_result = kpss(values, regression="c", nlags="auto")
    correlations = acf(values, nlags=168, fft=True)
    return {
        "n": float(len(values)),
        "adf_stat": float(adf_result[0]),
        "adf_p": float(adf_result[1]),
        "kpss_stat": float(kpss_result[0]),
        "kpss_p": float(kpss_result[1]),
        "acf_1": float(correlations[1]),
        "acf_24": float(correlations[24]),
        "acf_48": float(correlations[48]),
        "acf_168": float(correlations[168]),
    }


def fit_arma(stationary: pd.Series, order: tuple[int, int, int] = SELECTED_ORDER) -> object:
    return ARIMA(
        stationary.dropna(),
        order=order,
        trend="n",
        enforce_stationarity=True,
        enforce_invertibility=True,
    ).fit(method="innovations_mle")


def compare_candidates(stationary: pd.Series) -> tuple[pd.DataFrame, object]:
    rows: list[dict[str, float | int]] = []
    models: dict[tuple[int, int], object] = {}
    for p in range(MAX_ORDER + 1):
        for q in range(MAX_ORDER + 1):
            if p == 0 and q == 0:
                continue
            try:
                model = fit_arma(stationary, (p, 0, q))
            except (ValueError, np.linalg.LinAlgError):
                continue
            models[(p, q)] = model
            rows.append({"p": p, "q": q, "AIC": model.aic, "BIC": model.bic})

    table = pd.DataFrame(rows).sort_values("BIC").reset_index(drop=True)
    best = (int(table.loc[0, "p"]), int(table.loc[0, "q"]))
    if best != (SELECTED_ORDER[0], SELECTED_ORDER[2]):
        raise RuntimeError(f"Expected ARMA(1,2), but BIC selected ARMA{best}")
    return table, models[best]


def reconstruct_forecast(
    residual_forecast: np.ndarray,
    log_level_history: pd.Series,
    log_change_history: pd.Series,
    coefficients: pd.Series,
    constant: float,
) -> np.ndarray:
    log_levels = list(log_level_history.to_numpy(dtype=float))
    changes = list(log_change_history.dropna().to_numpy(dtype=float))
    forecasts: list[float] = []
    for residual in residual_forecast:
        predicted_change = constant + float(residual)
        for day, coefficient in enumerate(coefficients, start=1):
            predicted_change += float(coefficient) * changes[-DAILY_PERIOD * day]
        predicted_log_level = log_levels[-1] + predicted_change
        changes.append(predicted_change)
        log_levels.append(predicted_log_level)
        forecasts.append(predicted_log_level)
    return np.asarray(forecasts)


def holdout_forecast(
    hourly_target: pd.Series,
) -> tuple[object, pd.DataFrame, dict[str, dict[str, float]]]:
    train = hourly_target.iloc[:-HOLDOUT_HOURS]
    test = hourly_target.iloc[-HOLDOUT_HOURS:]
    train_change, train_stationary, coefficients, constant, _ = prewhiten(train)
    fitted = fit_arma(train_stationary)
    residual_forecast = fitted.forecast(HOLDOUT_HOURS).to_numpy()
    forecast_log = reconstruct_forecast(
        residual_forecast,
        np.log(train),
        train_change,
        coefficients,
        constant,
    )
    forecast = pd.Series(np.exp(forecast_log), index=test.index)
    daily_naive = hourly_target.shift(24).loc[test.index]
    weekly_naive = hourly_target.shift(168).loc[test.index]

    frame = pd.DataFrame(
        {
            "Actual": test,
            "ARMA_Forecast": forecast,
            "Daily_Naive": daily_naive,
            "Weekly_Naive": weekly_naive,
        }
    )

    def score(prediction: pd.Series) -> dict[str, float]:
        return {
            "RMSE": float(np.sqrt(mean_squared_error(test, prediction))),
            "MAE": float(mean_absolute_error(test, prediction)),
            "MAPE": float(np.mean(np.abs((test - prediction) / test)) * 100),
        }

    return fitted, frame, {
        "ARMA(1,2)": score(forecast),
        "Daily naive": score(daily_naive),
        "Weekly naive": score(weekly_naive),
    }


def write_stationarity_plot(log_change: pd.Series, stationary: pd.Series) -> None:
    stationary_values = stationary.dropna()
    confidence_limit = 1.96 / np.sqrt(len(stationary_values))
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    axes[0, 0].plot(log_change, linewidth=0.7)
    axes[0, 0].axhline(0, color="black", linewidth=0.8)
    axes[0, 0].set_title("Hourly first log difference")
    axes[0, 1].plot(stationary, linewidth=0.7)
    axes[0, 1].axhline(0, color="black", linewidth=0.8)
    axes[0, 1].set_title("Cleaned stationary series")
    plot_acf(
        stationary_values,
        lags=168,
        zero=False,
        fft=True,
        alpha=None,
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Stationary ACF with 95% CI")
    plot_pacf(
        stationary_values,
        lags=72,
        zero=False,
        method="ywm",
        alpha=None,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Stationary PACF with 95% CI")
    for axis in (axes[1, 0], axes[1, 1]):
        axis.axhspan(
            -confidence_limit,
            confidence_limit,
            color="tab:orange",
            alpha=0.22,
            label=f"95% CI: ±{confidence_limit:.4f}",
            zorder=0,
        )
        axis.axhline(confidence_limit, color="tab:orange", linestyle="--", linewidth=1)
        axis.axhline(-confidence_limit, color="tab:orange", linestyle="--", linewidth=1)
        axis.axvline(24, color="tab:red", linestyle="--", alpha=0.7)
        axis.legend(loc="lower right")
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT / "stationarity_acf_pacf.png", dpi=160)
    plt.close(fig)


def write_diagnostics(fitted: object) -> pd.DataFrame:
    residuals = fitted.resid
    ljung_box = acorr_ljungbox(
        residuals,
        lags=LJUNG_BOX_LAGS,
        model_df=3,
        return_df=True,
    )
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    axes[0, 0].plot(residuals, linewidth=0.7)
    axes[0, 0].axhline(0, color="black", linewidth=0.8)
    axes[0, 0].set_title("ARMA(1,2) residuals")
    plot_acf(residuals, lags=168, zero=False, fft=True, ax=axes[0, 1])
    axes[0, 1].set_title("Residual ACF")
    axes[0, 1].axvline(24, color="tab:red", linestyle="--", alpha=0.7)
    sm.qqplot(residuals, line="45", fit=True, ax=axes[1, 0])
    axes[1, 0].set_title("Residual Q–Q plot")
    axes[1, 1].bar([str(lag) for lag in LJUNG_BOX_LAGS], ljung_box["lb_pvalue"])
    axes[1, 1].axhline(0.05, color="tab:red", linestyle="--")
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_title("Ljung–Box p-values")
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT / "arma_diagnostics.png", dpi=160)
    plt.close(fig)
    return ljung_box


def write_forecast_plot(forecasts: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.plot(forecasts.index, forecasts["Actual"], color="black", linewidth=2, label="Actual")
    ax.plot(forecasts.index, forecasts["ARMA_Forecast"], label="ARMA(1,2)")
    ax.plot(
        forecasts.index,
        forecasts["Weekly_Naive"],
        linestyle="--",
        alpha=0.8,
        label="Weekly naïve",
    )
    ax.set_title("168-hour holdout")
    ax.set_ylabel("Power consumption")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT / "holdout_forecast.png", dpi=160)
    plt.close(fig)


def write_report(
    metrics: dict[str, float],
    coefficients: pd.Series,
    constant: float,
    minimum_root: float,
    comparison: pd.DataFrame,
    fitted: object,
    forecast_metrics: dict[str, dict[str, float]],
    ljung_box: pd.DataFrame,
) -> None:
    lines = [
        "Final hourly Zone 1 ARMA workflow",
        "",
        "Resampling: arithmetic mean of six ten-minute observations per hour",
        "Cleaning: first log difference followed by a stable seasonal AR(7)",
        "prefilter at lags 24, 48, ..., 168 hours",
        f"Prefilter constant: {constant:.8f}",
        "Prefilter coefficients: " + ", ".join(f"{value:.8f}" for value in coefficients),
        f"Minimum prefilter root modulus: {minimum_root:.6f}",
        "",
        "Stationarity diagnostics:",
        f"  n={int(metrics['n'])}",
        f"  ADF={metrics['adf_stat']:.6f}, p={metrics['adf_p']:.6g}",
        f"  KPSS={metrics['kpss_stat']:.6f}, p={metrics['kpss_p']:.6g}",
        f"  ACF[1]={metrics['acf_1']:.6f}",
        f"  ACF[24]={metrics['acf_24']:.6f}",
        f"  ACF[48]={metrics['acf_48']:.6f}",
        f"  ACF[168]={metrics['acf_168']:.6f}",
        "",
        "Order identification: stationary ACF and PACF both taper, indicating",
        "a mixed ARMA model. BIC over p,q=0..5 selects ARMA(1,2).",
        "",
        "Top BIC candidates:",
        comparison.head(10).to_string(index=False, float_format=lambda value: f"{value:.5f}"),
        "",
        "Full-sample ARMA(1,2) parameters:",
        *[f"  {name}: {value:.8f}" for name, value in fitted.params.items()],
        f"  AIC={fitted.aic:.4f}",
        f"  BIC={fitted.bic:.4f}",
        f"  minimum AR root modulus={float(np.min(np.abs(fitted.arroots))):.6f}",
        f"  minimum MA root modulus={float(np.min(np.abs(fitted.maroots))):.6f}",
        "",
        "168-hour holdout metrics:",
        *[
            f"  {name}: RMSE={values['RMSE']:.3f}, MAE={values['MAE']:.3f}, "
            f"MAPE={values['MAPE']:.3f}%"
            for name, values in forecast_metrics.items()
        ],
        "",
        "Residual Ljung-Box tests:",
        ljung_box.to_string(float_format=lambda value: f"{value:.6g}"),
        "",
        "LIMITATION: ARMA(1,2) is fitted to a verified stationary input and",
        "captures short-run dependence (12-hour Ljung-Box p > 0.05), but its",
        "24-, 48-, and 168-hour residual tests reject white noise. The weekly",
        "naïve benchmark also performs better on this holdout. The fitted model",
        "is therefore a documented baseline, not a fully adequate final model;",
        "a multiple-seasonal model is the statistically appropriate next step.",
    ]
    (OUTPUT / "model_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    hourly = load_and_resample()
    log_change, stationary, coefficients, constant, minimum_root = prewhiten(hourly[TARGET])
    metrics = stationarity_metrics(stationary)
    comparison, full_model = compare_candidates(stationary)
    _, forecasts, forecast_metrics = holdout_forecast(hourly[TARGET])
    ljung_box = write_diagnostics(full_model)

    hourly[LOG_CHANGE_COLUMN] = log_change
    hourly[STATIONARY_COLUMN] = stationary
    hourly.to_csv(OUTPUT / "hourly_zone1.csv", index_label="Datetime")
    forecasts.to_csv(OUTPUT / "holdout_forecast.csv", index_label="Datetime")
    full_model.save(OUTPUT / "arma_model.pkl")

    write_stationarity_plot(log_change, stationary)
    write_forecast_plot(forecasts)
    write_report(
        metrics,
        coefficients,
        constant,
        minimum_root,
        comparison,
        full_model,
        forecast_metrics,
        ljung_box,
    )

    print(f"ADF p={metrics['adf_p']:.6g}; KPSS p={metrics['kpss_p']:.6g}")
    print("BIC selected ARMA(1,2)")
    print(
        f"ARMA RMSE={forecast_metrics['ARMA(1,2)']['RMSE']:.3f}; "
        f"weekly-naive RMSE={forecast_metrics['Weekly naive']['RMSE']:.3f}"
    )


if __name__ == "__main__":
    main()
