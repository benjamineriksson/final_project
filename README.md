# Final Project — Hourly Zone 1 ARMA

This is a self-contained workflow for hourly Zone 1 power consumption:

1. validate the regular ten-minute source data;
2. downsample all numeric measurements to hourly means;
3. produce a stationary target using a first log difference and stable
   daily/weekly prefilter;
4. inspect ACF/PACF and compare low-order ARMA candidates by BIC;
5. fit `ARMA(1,2)` and evaluate a 168-hour holdout; and
6. report residual ACF and Ljung–Box diagnostics without hiding model failure.

Run from this directory:

```bash
./run.sh
```

`run.sh` creates an isolated `.venv`, installs the pinned dependencies, and
runs the complete workflow. Python 3.12.9 was used for the committed results.

To run manually instead:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python src/run_workflow.py
```

Inputs are in `data/`. Generated data, plots, the serialized model, forecasts,
and the full statistical report are in `output/`.

## Interpretation

The model input is stationary by ADF, KPSS, and ACF behavior. ARMA(1,2) is the
minimum-BIC low-order candidate and captures short-run dependence. Its residuals
retain significant longer seasonal dependence, so it is retained as a baseline
rather than represented as a fully adequate model.
