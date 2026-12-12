# Tourism Trend Detector

An analytics feature for the **TripMate Admin** page. It looks at tourist reviews and answers four questions:

1. Which places are **rising** or **declining** in popularity?
2. Which months are the **busiest** and the **quietest**?
3. How many reviews should we **expect** in the next 12 months?
4. Which places do we **not have enough data** about?

---

## Why is it useful?

The admin can make decisions from numbers instead of guesses:

| Question | Where the answer comes from | Example decision |
|---|---|---|
| Which places are gaining interest? | Trend table | Feature them on the home page |
| Which places are losing interest? | Trend table | Review their content and photos |
| When is the busy season? | Seasonality | Plan offers before July–September |
| What is coming next? | Forecast | Prepare for busy and slow months |

---

## Files

| File | What it is |
|---|---|
| `Transaction.xlsx` | 52,930 user reviews (one row = one review) |
| `attraction.csv` | 1,698 attractions (name, type, rating, location) |
| `main.py` | The analysis and the model |

### The data

**`Transaction.xlsx`** (January 2013 – October 2022)

| Column | Meaning |
|---|---|
| `UserId` | Who wrote the review |
| `VisitYear`, `VisitMonth` | When the visit happened |
| `AttractionId` | Which place (links to `attraction.csv`) |
| `Rating` | 1 to 5 stars |
| `VisitMode` | A code from 1 to 5 (its meaning is not in the files, so we do not use it) |

**`attraction.csv`** has one row per place. Only **30 places** have reviews, and all of them are in **Indonesia**. The country, city and continent columns contain errors (for example Kuta Beach is listed under Cameroon), so we do not use them.

---

## How the code works

### Step 1 – Prepare the data
- Keep only the 30 places that have reviews.
- Assign each place to a destination using its ID: **Bali**, **Malang** or **Yogyakarta** (10 places each).
- Join reviews with place names.
- Keep **2013–2019** only (52,119 reviews). Later years have too few reviews (2021 has only 35).

### Step 2 – Count reviews per year
Group the reviews by destination (or place) and year. The result is a table: rows are places, columns are years.

### Step 3 – Detect the trend
Total reviews rise until 2016 and fall afterwards for **every** place, so comparing raw counts would label almost everything as "Declining". Instead we compare each place's **share** of all reviews:

1. Share of the year = place reviews ÷ all reviews that year.
2. Average share in **2014–2016** versus average share in **2017–2019**.
3. Label by the change:
   - **Rising**: +10% or more
   - **Declining**: −10% or less
   - **Stable**: in between
   - **Not enough data**: fewer than 50 reviews in either period

We also calculate `raw_change_%` (change in the real number of reviews). A place can be "Rising" by share while its real count is flat, because the other places fell faster.

### Step 4 – Seasonality
For each year, calculate each month's share of that year's reviews, multiply by 12, and average across years. The result is an **index**: `1.0` is an average month, `1.15` is 15% busier than average.

### Step 5 – Forecast (Machine Learning)
- **Model:** Holt-Winters (Triple Exponential Smoothing), from `statsmodels`.
- **Input:** one series of 84 numbers, the number of reviews in each month from January 2013 to December 2019.
- **What it learns:** the general level, the direction (up or down, slowing over time), and a pattern that repeats every 12 months.
- **Training:** 2013–2018 (72 months).
- **Testing:** the model predicts 2019 without seeing it, and we compare with the real values.
- **Final model:** retrained on all 84 months, then predicts the next 12 months.

---

## Results

### Trends (places with at least 50 reviews in each period)

| Result | Count | Examples |
|---|---|---|
| Rising | 11 | Tegenungan Waterfall (+142% real growth), Malioboro Road (+67%), Water Castle (+39%), Kuta Beach (+35%), Nusa Dua Beach (+28%) |
| Declining | 8 | Uluwatu Temple (−67%), Tanah Lot Temple (−53%), Waterbom Bali (−50%) |
| Stable | 2 | Sacred Monkey Forest Sanctuary, Sewu Temple |
| Not enough data | 9 | Most Malang places (very few reviews) |

### Seasonality

| Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.92 | 0.80 | 0.86 | 1.02 | 0.99 | 1.02 | 1.15 | 1.14 | 1.12 | 1.07 | 0.88 | 1.04 |

Busiest season: **July–September**. Quietest months: **February, March and November**.

### Forecast accuracy (tested on 2019)

| | Error |
|---|---|
| Holt-Winters model | **21.6%** |
| Simple baseline (2019 = 2018) | 26.2% |

Error is measured as: total absolute difference ÷ total real reviews. The model beats the baseline.

### Forecast for the next 12 months

```
Jan 300 | Feb 203 | Mar 227 | Apr 331 | May 311 | Jun 317
Jul 382 | Aug 408 | Sep 394 | Oct 365 | Nov 245 | Dec 344
```
Total: 3,827 reviews, compared with 5,913 in 2019.

---

## How to run

```bash
pip install pandas openpyxl statsmodels matplotlib
python main.py
```

Put `main.py`, `Transaction.xlsx` and `attraction.csv` in the same folder. The script prints the tables and shows a chart of the real data and the forecast.

---

## Using it in the website

**Who uses it:** the admin, from a new page called *Tourism Trend Detector*.

**Planned flow:**

```
main.py  ->  trends.json  ->  Backend (Django endpoint)  ->  Admin page (React)
```

1. `main.py` saves its results in a `trends.json` file.
2. The backend exposes the file through an endpoint, for example `GET /admin/trends/`.
3. The Admin page calls the endpoint and shows:
   - a **trend table** with colored labels (Rising / Declining / Stable),
   - a **seasonality** chart for the 12 months,
   - a **forecast** chart: real months followed by the predicted 12 months,
   - an **accuracy card** (model error compared with the baseline).

**Input:** the admin does not type anything. The backend uses the monthly review counts.

**Output example:**

```json
{
  "forecast_next_12_months": [300, 203, 227, 331, 311, 317, 382, 408, 394, 365, 245, 344],
  "model_error_pct": 21.6,
  "baseline_error_pct": 26.2
}
```

**Adding new data later:** new reviews must have the same shape: place ID, year, month and rating. Run the script again and the model is retrained from scratch on all the data. For automatic updates, the website needs a table that stores each rating with its date.

---

## Limitations

- The data is **historical** (2013–2019). The forecast continues the old pattern; it is not a prediction of real current tourism.
- Counts are **reviews**, used as a sign of tourist interest, not real visitor numbers.
- Only **30 places in Indonesia** are covered. Places in other countries need their own data.
- Malang has very few reviews, so its results are less reliable.
- The model was tested on **one year** only, and it predicts the **total**, not each place separately.
- "Rising" by share can still mean the real number of reviews stayed flat. Check `raw_change_%`.
