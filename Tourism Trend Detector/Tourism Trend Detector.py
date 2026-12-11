import pandas as pd

tx = pd.read_excel("Transaction.xlsx")
att = pd.read_csv("attraction.csv")

att = att[att["attraction_id"].isin(tx["AttractionId"])].copy()

att["destination"] = "Yogyakarta"
att.loc[att["attraction_id"] <= 975, "destination"] = "Malang"
att.loc[att["attraction_id"] <= 841, "destination"] = "Bali"

df = tx.merge(att[["attraction_id", "attraction_name", "destination"]],left_on="AttractionId", right_on="attraction_id")

df = df[(df["VisitYear"] >= 2013) & (df["VisitYear"] <= 2019)]

print(df.shape)
print(df["destination"].value_counts())


yearly = df.groupby(["destination", "VisitYear"]).size().unstack(fill_value=0)
print(yearly)

share = yearly / yearly.sum() * 100
print(share.round(1))


prev = share[[2014, 2015, 2016]].mean(axis=1)
recent = share[[2017, 2018, 2019]].mean(axis=1)

change = (recent - prev) / prev * 100
print(change.round(1))


def label(c):
    if c >= 10:
        return "Rising"
    elif c <= -10:
        return "Declining"
    else:
        return "Stable"

print(change.apply(label))


yearly_p = df.groupby(["attraction_name", "VisitYear"]).size().unstack(fill_value=0)

share_p = yearly_p / yearly_p.sum() * 100

prev_p = share_p[[2014, 2015, 2016]].mean(axis=1)
recent_p = share_p[[2017, 2018, 2019]].mean(axis=1)
change_p = (recent_p - prev_p) / prev_p * 100

result = pd.DataFrame({"change_%": change_p.round(1), "trend": change_p.apply(label)})
print(result.sort_values("change_%"))

result["n_prev"] = yearly_p[[2014, 2015, 2016]].sum(axis=1)
result["n_recent"] = yearly_p[[2017, 2018, 2019]].sum(axis=1)

small = (result["n_prev"] < 50) | (result["n_recent"] < 50)
result.loc[small, "trend"] = "Not enough data"

result["raw_change_%"] = ((result["n_recent"] - result["n_prev"]) / result["n_prev"] * 100).round(1)
print(result.sort_values("change_%"))


monthly = df.groupby(["VisitYear", "VisitMonth"]).size().unstack(fill_value=0)

season = (monthly.div(monthly.sum(axis=1), axis=0) * 12).mean()
print(season.round(2))

series = df.groupby(["VisitYear", "VisitMonth"]).size().values.astype(float)

train = series[:72]
test = series[72:]

print(len(series), len(train), len(test))


from statsmodels.tsa.holtwinters import ExponentialSmoothing

model = ExponentialSmoothing(train, trend="add", damped_trend=True, seasonal="add", seasonal_periods=12).fit()

pred = model.forecast(12)

error = abs(test - pred).sum() / test.sum() * 100
print("Model error %:", round(error, 1))

baseline = train[-12:]
base_error = abs(test - baseline).sum() / test.sum() * 100
print("Baseline error %:", round(base_error, 1))

final = ExponentialSmoothing(series, trend="add", damped_trend=True,seasonal="add", seasonal_periods=12).fit()

future = final.forecast(12).clip(min=0)
print(future.round())

import matplotlib.pyplot as plt

plt.plot(range(84), series, label="Actual")
plt.plot(range(84, 96), future, label="Forecast")
plt.legend()
plt.title("Monthly reviews: actual vs forecast")
plt.show()