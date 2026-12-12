import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from chatbot_api import router as chat_router

app = FastAPI(title="TripMate AI - Complete Backend API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_PATH = "attraction_ready.csv"
MODEL_PATH = "trip_price_model.joblib"

df = pd.read_csv(DATA_PATH)
price_model = joblib.load(MODEL_PATH)

TYPE_COL = "attracion_type" if "attracion_type" in df.columns else "attraction_type"
FALLBACK_IMG = "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e3/Kheops-Pyramid.jpg/800px-Kheops-Pyramid.jpg"

df["attraction_country"] = df["attraction_country"].fillna("Unknown").astype(str)
df["attraction_city"] = df["attraction_city"].fillna("Unknown").astype(str)
df["attraction_name"] = df["attraction_name"].fillna("Unknown").astype(str)
df["attraction_address"] = df.get("attraction_address", pd.Series(["N/A"] * len(df))).fillna("N/A").astype(str)
df[TYPE_COL] = df[TYPE_COL].fillna("General").astype(str)
df["attraction_rating"] = pd.to_numeric(df["attraction_rating"], errors="coerce").fillna(4.3)
df["ticket_price_egp"] = pd.to_numeric(df["ticket_price_egp"], errors="coerce").fillna(150.0)
df["avg_hotel_night_egp"] = pd.to_numeric(df["avg_hotel_night_egp"], errors="coerce").fillna(1500.0)
df["image_url"] = df["image_url"].fillna(FALLBACK_IMG).astype(str)


class RecommendRequest(BaseModel):
    country: str | None = Field(default=None, example="Egypt")
    city: str | None = Field(default=None, example="Cairo")
    preferred_types: list[str] | None = Field(default=None, example=["History", "Market"])
    budget: str = Field(default="Medium", example="Medium")
    trip_type: str = Field(default="Solo", example="Couple")
    days: int = Field(default=3, ge=1, le=30, example=3)
    top_k: int = Field(default=10, ge=1, le=50, example=10)


def format_place_row(row: pd.Series) -> dict:
    return {
        "attraction_id": int(row["attraction_id"]),
        "attraction_name": row["attraction_name"],
        "attraction_country": row["attraction_country"],
        "attraction_city": row["attraction_city"],
        "attraction_address": row["attraction_address"],
        "attraction_type": row[TYPE_COL],
        "attraction_rating": round(float(row["attraction_rating"]), 2),
        "ticket_price_egp": round(float(row["ticket_price_egp"]), 2),
        "avg_hotel_night_egp": round(float(row["avg_hotel_night_egp"]), 2),
        "image_url": row["image_url"],
    }


@app.get("/api/attractions")
def get_attractions(
    country: str | None = Query(default=None),
    city: str | None = Query(default=None),
    place_type: str | None = Query(default=None),
    search: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
):
    filtered = df.copy()

    if country:
        filtered = filtered[filtered["attraction_country"].str.lower() == country.strip().lower()]
    if city:
        filtered = filtered[filtered["attraction_city"].str.lower() == city.strip().lower()]
    if place_type:
        filtered = filtered[filtered[TYPE_COL].str.lower() == place_type.strip().lower()]
    if search:
        q = search.strip().lower()
        filtered = filtered[
            filtered["attraction_name"].str.lower().str.contains(q, na=False)
            | filtered["attraction_city"].str.lower().str.contains(q, na=False)
        ]

    filtered = filtered.sort_values(by="attraction_rating", ascending=False).head(limit)
    places = [format_place_row(row) for _, row in filtered.iterrows()]

    return {"count": len(places), "places": places}


@app.post("/api/recommend-places")
def recommend_places(req: RecommendRequest):
    filtered = df.copy()

    if req.country:
        filtered = filtered[filtered["attraction_country"].str.lower() == req.country.strip().lower()]
    if req.city:
        filtered = filtered[filtered["attraction_city"].str.lower() == req.city.strip().lower()]
    if req.preferred_types:
        types_lower = [t.strip().lower() for t in req.preferred_types]
        type_matched = filtered[filtered[TYPE_COL].str.lower().isin(types_lower)]
        if not type_matched.empty:
            filtered = type_matched

    if filtered.empty:
        filtered = df.copy()

    ranked = filtered.sort_values(by="attraction_rating", ascending=False).head(req.top_k)
    places = [format_place_row(row) for _, row in ranked.iterrows()]

    top_place = ranked.iloc[0]
    sample_features = pd.DataFrame([{
        "attraction_country": top_place["attraction_country"],
        "attraction_city": top_place["attraction_city"],
        TYPE_COL: top_place[TYPE_COL],
        "budget": req.budget,
        "trip_type": req.trip_type,
        "days": req.days,
        "attraction_rating": float(ranked["attraction_rating"].mean()),
    }])

    predicted_total = float(price_model.predict(sample_features)[0])

    return {
        "estimated_total_trip_egp": round(predicted_total, 2),
        "count": len(places),
        "places": places,
    }


@app.get("/api/attractions/{attraction_id}")
def get_attraction_by_id(attraction_id: int):
    match = df[df["attraction_id"] == attraction_id]
    if match.empty:
        raise HTTPException(status_code=404, detail="Attraction not found")
    return format_place_row(match.iloc[0])


# ربط الشات بوت بنفس السيرفر
app.include_router(chat_router)