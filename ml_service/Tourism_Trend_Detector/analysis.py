
import pandas as pd
import numpy as np

from pathlib import Path
from statsmodels.tsa.holtwinters import ExponentialSmoothing


BASE_DIR = Path(__file__).resolve().parent


# =====================================
# 1. LOAD AND PREPARE DATA
# =====================================

def load_data():

    tx = pd.read_excel(BASE_DIR / "Transaction.xlsx")
    att = pd.read_csv(BASE_DIR / "attraction.csv")

    att = att[
        att["attraction_id"].isin(tx["AttractionId"])
    ].copy()

    att["destination"] = "Yogyakarta"

    att.loc[att["attraction_id"] <= 975, "destination"] = "Malang"
    att.loc[att["attraction_id"] <= 841, "destination"] = "Bali"

    df = tx.merge(
        att[["attraction_id", "attraction_name", "destination"]],
        left_on="AttractionId",
        right_on="attraction_id"
    )

    df = df[
        (df["VisitYear"] >= 2013) &
        (df["VisitYear"] <= 2019)
    ].copy()

    return df


# =====================================
# 2. HELPER FUNCTION
# =====================================

def label(change):

    if change is None or not np.isfinite(change):
        return "Not enough data"

    if change >= 10:
        return "Rising"

    elif change <= -10:
        return "Declining"

    return "Stable"


def calculate_change(prev, recent):

    if pd.isna(prev) or pd.isna(recent) or prev == 0:
        return None

    return round(((recent - prev) / prev) * 100, 1)


# =====================================
# 3. DESTINATION ANALYSIS
# =====================================

def destination_analysis(df):

    yearly = (
        df.groupby(["destination", "VisitYear"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=range(2013, 2020), fill_value=0)
    )

    share = yearly.div(
        yearly.sum(axis=0).replace(0, np.nan),
        axis=1
    ) * 100

    prev = share[[2014, 2015, 2016]].mean(axis=1)
    recent = share[[2017, 2018, 2019]].mean(axis=1)

    results = []

    for destination in yearly.index:

        change = calculate_change(
            prev[destination],
            recent[destination]
        )

        results.append({
            "destination": destination,
            "previous_share": round(float(prev[destination]), 1),
            "recent_share": round(float(recent[destination]), 1),
            "change_percent": change,
            "trend": label(change)
        })

    return results


# =====================================
# 4. ATTRACTION ANALYSIS
# =====================================

def attraction_analysis(df):

    yearly = (
        df.groupby(["attraction_name", "VisitYear"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=range(2013, 2020), fill_value=0)
    )

    share = yearly.div(
        yearly.sum(axis=0).replace(0, np.nan),
        axis=1
    ) * 100

    prev = share[[2014, 2015, 2016]].mean(axis=1)
    recent = share[[2017, 2018, 2019]].mean(axis=1)

    results = []

    for attraction in yearly.index:

        n_prev = int(
            yearly.loc[attraction, [2014, 2015, 2016]].sum()
        )

        n_recent = int(
            yearly.loc[attraction, [2017, 2018, 2019]].sum()
        )

        change = calculate_change(
            prev[attraction],
            recent[attraction]
        )

        raw_change = calculate_change(n_prev, n_recent)

        trend = label(change)

        if n_prev < 50 or n_recent < 50:
            trend = "Not enough data"

        results.append({
            "attraction_name": attraction,
            "change_percent": change,
            "trend": trend,
            "n_prev": n_prev,
            "n_recent": n_recent,
            "raw_change_percent": raw_change
        })

    results.sort(
        key=lambda x: (
            x["change_percent"] is None,
            x["change_percent"] if x["change_percent"] is not None else 0
        )
    )

    return results


# =====================================
# 5. SEASONALITY ANALYSIS
# =====================================

def seasonality_analysis(df):

    years = range(2013, 2020)

    monthly = (
        df.groupby(["VisitYear", "VisitMonth"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=years, columns=range(1, 13), fill_value=0)
    )

    season = (
        monthly.div(
            monthly.sum(axis=1).replace(0, np.nan),
            axis=0
        ) * 12
    ).mean()

    results = []

    for month, value in season.items():

        if pd.isna(value):
            continue

        results.append({
            "month": int(month),
            "seasonal_index": round(float(value), 2)
        })

    return results


# =====================================
# 6. TIME SERIES PREPARATION
# =====================================

def prepare_time_series(df):

    years = range(2013, 2020)

    full_months = pd.MultiIndex.from_product(
        [years, range(1, 13)],
        names=["VisitYear", "VisitMonth"]
    )

    series = (
        df.groupby(["VisitYear", "VisitMonth"])
        .size()
        .reindex(full_months, fill_value=0)
        .values.astype(float)
    )

    return series


# =====================================
# 7. FORECAST ANALYSIS
# =====================================

def forecast_analysis(df):

    series = prepare_time_series(df)

    train = series[:72]
    test = series[72:]

    model = ExponentialSmoothing(
        train,
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=12
    ).fit()

    pred = model.forecast(12)

    model_error = (
        abs(test - pred).sum() / test.sum() * 100
        if test.sum() > 0 else None
    )

    baseline = train[-12:]

    baseline_error = (
        abs(test - baseline).sum() / test.sum() * 100
        if test.sum() > 0 else None
    )

    final_model = ExponentialSmoothing(
        series,
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=12
    ).fit()

    future = np.clip(final_model.forecast(12), 0, None)

    predictions = []

    for i, value in enumerate(future):

        predictions.append({
            "year": 2020 + (i // 12),
            "month": (i % 12) + 1,
            "predicted_visits": int(round(float(value)))
        })

    return {
        "model_error_percent": (
            round(float(model_error), 1)
            if model_error is not None else None
        ),
        "baseline_error_percent": (
            round(float(baseline_error), 1)
            if baseline_error is not None else None
        ),
        "predictions": predictions
    }


# =====================================
# 8. RUN ALL ANALYSIS
# =====================================

def run_all_analysis():

    df = load_data()

    results = {

        "dataset_info": {
            "total_records": int(len(df)),
            "destinations_count": int(df["destination"].nunique()),
            "attractions_count": int(df["attraction_name"].nunique())
        },

        "destination_analysis": destination_analysis(df),

        "attraction_analysis": attraction_analysis(df),

        "seasonality": seasonality_analysis(df),

        "forecast": forecast_analysis(df)
    }

    return results
