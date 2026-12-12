import os
import re
import requests
import pandas as pd
from typing import Optional
from fastapi import APIRouter, HTTPException
from ollama import Client
from pydantic import BaseModel, Field, field_validator
from recommender_engine import TwoTowerRecommender, detect_visit_mode_from_text

OLLAMA_MODEL = "qwen2.5:3b"
ollama_client = Client(host="http://127.0.0.1:11434")

DATA_PATH = (
    "attraction_ready.csv"
    if os.path.exists("attraction_ready.csv")
    else "attraction_with_prices.csv"
)

df = pd.read_csv(DATA_PATH)
TYPE_COL = "attracion_type" if "attracion_type" in df.columns else "attraction_type"
FALLBACK_IMG = "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e3/Kheops-Pyramid.jpg/800px-Kheops-Pyramid.jpg"

df["attraction_country"] = df["attraction_country"].fillna("Unknown").astype(str)
df["attraction_city"] = df["attraction_city"].fillna("Unknown").astype(str)
df["attraction_name"] = df["attraction_name"].fillna("Unknown").astype(str)
df["attraction_address"] = df.get("attraction_address", pd.Series(["N/A"] * len(df))).fillna("N/A").astype(str)

# تنظيف عمود النوع من الأرقام العشوائية مثل "91" أو "82"
df[TYPE_COL] = (
    df[TYPE_COL]
    .fillna("General")
    .astype(str)
    .apply(
        lambda x: "Attraction"
        if x.strip().isdigit() or x.strip().lower() in ("", "nan", "none")
        else x.strip()
    )
)

df["attraction_rating"] = pd.to_numeric(df["attraction_rating"], errors="coerce").fillna(4.3)
df["ticket_price_egp"] = pd.to_numeric(df.get("ticket_price_egp", 150.0), errors="coerce").fillna(150.0)
df["avg_hotel_night_egp"] = pd.to_numeric(df.get("avg_hotel_night_egp", 1500.0), errors="coerce").fillna(1500.0)
df["avg_transport_egp"] = pd.to_numeric(df.get("avg_transport_egp", 600.0), errors="coerce").fillna(600.0)
df["image_url"] = df.get("image_url", pd.Series([FALLBACK_IMG] * len(df))).fillna(FALLBACK_IMG).astype(str)

recommender = TwoTowerRecommender(df)

AR_TO_EN_LOCATIONS = {
    "مصر": "Egypt",
    "القاهرة": "Cairo",
    "الجيزة": "Cairo",
    "الاسكندرية": "Alexandria",
    "الإسكندرية": "Alexandria",
    "اسكندرية": "Alexandria",
    "شرم الشيخ": "Sharm El Sheikh",
    "شرم": "Sharm El Sheikh",
    "الاقصر": "Luxor",
    "الأقصر": "Luxor",
    "اسوان": "Aswan",
    "أسوان": "Aswan",
    "الغردقة": "Hurghada",
    "دهب": "Dahab",
    "فرنسا": "France",
    "باريس": "Paris",
    "ايطاليا": "Italy",
    "إيطاليا": "Italy",
    "روما": "Rome",
    "الامارات": "United Arab Emirates",
    "الإمارات": "United Arab Emirates",
    "دبي": "Dubai",
    "تركيا": "Turkey",
    "اسطنبول": "Istanbul",
    "إسطنبول": "Istanbul",
    "تشاد": "Chad",
}

ALL_COUNTRIES = df["attraction_country"].unique().tolist()
ALL_CITIES = df["attraction_city"].unique().tolist()


class ChatMessage(BaseModel):
    role: str = Field(..., example="user")
    content: str = Field(..., example="عايز أسافر القاهرة 3 أيام أنا وعيلتي")


class ChatRequest(BaseModel):
    message: str = Field(..., example="عايز أسافر القاهرة 3 أيام")
    days: Optional[int] = Field(default=None, example=3)
    visit_mode: Optional[str] = Field(default=None, example="Family")
    user_country: Optional[str] = Field(default="Egypt", example="Egypt")
    user_city: Optional[str] = Field(default="Cairo", example="Cairo")
    country: Optional[str] = Field(default=None, example=None)
    city: Optional[str] = Field(default=None, example=None)
    history: list[ChatMessage] = Field(default_factory=list)

    @field_validator("country", "city", "user_country", "user_city", "visit_mode", mode="before")
    @classmethod
    def clean_default_strings(cls, v):
        if isinstance(v, str) and v.strip().lower() in ("", "string", "null", "none"):
            return None
        return v

    @field_validator("days", mode="before")
    @classmethod
    def clean_default_days(cls, v):
        if v in (None, 0, "", "string"):
            return None
        return v


def extract_days_from_text(text: str, explicit_days: int | None = None) -> int:
    if explicit_days is not None:
        return max(1, min(explicit_days, 14))

    arabic_digits = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
    norm_text = text.translate(arabic_digits).lower()

    match = re.search(r"\b(\d{1,2})\s*(?:days?|day|أيام|ايام|يوم)\b", norm_text)
    if match:
        return max(1, min(int(match.group(1)), 14))

    word_patterns = [
        (r"اسبوعين|أسبوعين|two weeks", 14),
        (r"اسبوع|أسبوع|one week|a week", 7),
        (r"يومين|two days", 2),
        (r"(?:ثلاثة|ثلاث|تلات|تلاتة)\s*(?:أيام|ايام)", 3),
        (r"(?:أربعة|اربع|أربع|اربعة)\s*(?:أيام|ايام)", 4),
        (r"(?:خمسة|خمس)\s*(?:أيام|ايام)", 5),
        (r"(?:ستة|ست)\s*(?:أيام|ايام)", 6),
        (r"(?:سبعة|سبع)\s*(?:أيام|ايام)", 7),
        (r"يوم واحد|one day", 1),
    ]
    for pattern, num_days in word_patterns:
        if re.search(pattern, norm_text):
            return num_days

    return 3


def format_place(row: pd.Series) -> dict:
    return {
        "attraction_id": int(row["attraction_id"]),
        "attraction_name": row["attraction_name"],
        "attraction_city": row["attraction_city"],
        "attraction_country": row["attraction_country"],
        "attraction_address": row["attraction_address"],
        "attraction_type": row[TYPE_COL],
        "attraction_rating": round(float(row["attraction_rating"]), 2),
        "recommendation_score": round(float(row.get("recommendation_score", 0.0)), 4),
        "ticket_price_egp": round(float(row["ticket_price_egp"]), 2),
        "avg_hotel_night_egp": round(float(row["avg_hotel_night_egp"]), 2),
        "avg_transport_egp": round(float(row["avg_transport_egp"]), 2),
        "image_url": row["image_url"],
    }


def get_personalized_places(
    user_text: str,
    num_days: int,
    visit_mode: str,
    user_country: str,
    user_city: str,
    explicit_country: str | None,
    explicit_city: str | None,
) -> tuple[pd.DataFrame, str]:
    text_lower = user_text.lower()
    matched_city = explicit_city
    matched_country = explicit_country

    if not matched_city and not matched_country:
        for ar_name, en_name in AR_TO_EN_LOCATIONS.items():
            if ar_name in user_text:
                if en_name in ALL_COUNTRIES:
                    matched_country = en_name
                else:
                    matched_city = en_name
                break

    if not matched_city:
        for c in ALL_CITIES:
            if c != "Unknown" and c.lower() in text_lower:
                matched_city = c
                break

    if not matched_country:
        for country in ALL_COUNTRIES:
            if country != "Unknown" and country.lower() in text_lower:
                matched_country = country
                break

    needed_places = min(num_days * 3, 21)

    if matched_city:
        city_df = df[df["attraction_city"].str.lower() == matched_city.lower()]
        if city_df.empty:
            return pd.DataFrame(), matched_city
        location_label = matched_city
        candidates = city_df
        if len(candidates) < num_days * 2:
            parent_country = city_df.iloc[0]["attraction_country"]
            extra_df = df[
                (df["attraction_country"] == parent_country)
                & (~df["attraction_id"].isin(candidates["attraction_id"]))
            ]
            candidates = pd.concat([candidates, extra_df])
    elif matched_country:
        country_df = df[df["attraction_country"].str.lower() == matched_country.lower()]
        if country_df.empty:
            return pd.DataFrame(), matched_country
        location_label = matched_country
        candidates = country_df
    else:
        location_label = "Top Destinations"
        candidates = df.copy()

    ranked_df = recommender.rank_places(
        candidate_df=candidates,
        visit_mode=visit_mode,
        user_country=user_country,
        user_city=user_city,
        top_k=needed_places,
    )
    return ranked_df.drop_duplicates(subset=["attraction_id"]), location_label


def distribute_places_by_days(places_df: pd.DataFrame, num_days: int) -> list[dict]:
    places = [format_place(row) for _, row in places_df.iterrows()]

    day_buckets: list[list[dict]] = [[] for _ in range(num_days)]
    for idx, place in enumerate(places):
        day_index = idx % num_days
        if len(day_buckets[day_index]) < 3:
            day_buckets[day_index].append(place)

    itinerary = []
    for day_num in range(1, num_days + 1):
        day_places = day_buckets[day_num - 1]
        day_tickets = sum(p["ticket_price_egp"] for p in day_places)
        itinerary.append({
            "day": day_num,
            "places_count": len(day_places),
            "estimated_day_tickets_egp": round(day_tickets, 2),
            "places": day_places,
        })

    return itinerary


def build_day_by_day_prompt_context(
    itinerary: list[dict],
    num_days: int,
    avg_hotel: float,
    avg_transport: float,
    estimated_total: float,
) -> str:
    lines = []
    for day_info in itinerary:
        lines.append(f"Day {day_info['day']}:")
        for p in day_info["places"]:
            lines.append(
                f"  - {p['attraction_name']} ({p['attraction_city']}) | Type: {p['attraction_type']} | "
                f"Rating: {p['attraction_rating']}/5 | Ticket: {p['ticket_price_egp']} EGP"
            )
    lines.append(
        f"\nExact Cost Breakdown (Do NOT recalculate, copy exact numbers):\n"
        f"- Avg Hotel per Night: {avg_hotel} EGP (for {num_days} nights)\n"
        f"- Avg Transport: {avg_transport} EGP\n"
        f"- Total Estimated Trip Cost: {estimated_total} EGP"
    )
    return "\n".join(lines)


router = APIRouter(prefix="/api", tags=["TripMate Chatbot"])


@router.post("/chat")
def chat_with_tripmate(req: ChatRequest):
    num_days = extract_days_from_text(req.message, req.days)
    visit_mode = detect_visit_mode_from_text(req.message, req.visit_mode)
    safe_user_country = req.user_country or "Egypt"
    safe_user_city = req.user_city or "Cairo"

    places_df, location_label = get_personalized_places(
        user_text=req.message,
        num_days=num_days,
        visit_mode=visit_mode,
        user_country=safe_user_country,
        user_city=safe_user_city,
        explicit_country=req.country,
        explicit_city=req.city,
    )

    # لو المدينة المطلوبة ملهاش أماكن في الداتا سيت، نرجع رد واضح بدون هلوسة من الـ LLM
    if places_df.empty:
        return {
            "reply": f"عذراً، لا تتوفر حالياً أماكن سياحية مسجلة لـ {location_label} في قاعدة البيانات. جرب تسأل عن مدينة تانية زي القاهرة أو الإسكندرية أو الأقصر.",
            "detected_location": location_label,
            "detected_visit_mode": visit_mode,
            "recommender_engine": "Two-Tower Neural Network" if recommender.is_ready else "Rating Fallback",
            "trip_days": num_days,
            "estimated_total_egp": 0.0,
            "itinerary": [],
            "suggested_places": [],
        }

    itinerary = distribute_places_by_days(places_df, num_days)

    # حساب التكاليف الأول في البايثون عشان الـ LLM يكتب الرقم الصحيح بدون غلطات حسابية
    all_assigned_places = [p for d in itinerary for p in d["places"]]
    total_tickets = sum(p["ticket_price_egp"] for p in all_assigned_places)
    avg_hotel = all_assigned_places[0]["avg_hotel_night_egp"] if all_assigned_places else 1500.0
    avg_transport = all_assigned_places[0]["avg_transport_egp"] if all_assigned_places else 600.0
    estimated_total = round(total_tickets + (avg_hotel * num_days) + avg_transport, 2)

    schedule_context = build_day_by_day_prompt_context(
        itinerary=itinerary,
        num_days=num_days,
        avg_hotel=avg_hotel,
        avg_transport=avg_transport,
        estimated_total=estimated_total,
    )

    # System Prompt صارم لمنع التأليف والحروف الصينية وكشف الكواليس
    system_prompt = f"""You are TripMate AI, a friendly and expert travel planner.
Strict Rules:
1. Reply in the EXACT same language as the user's message (warm natural Egyptian Arabic if the user wrote in Arabic; natural English if in English). NEVER output Chinese characters or any other foreign script.
2. Present the {visit_mode} trip organized strictly into {num_days} days (Day 1 to Day {num_days}) using ONLY the exact places listed below. Do NOT invent new places, do NOT move places between days, and do NOT change prices.
3. Suggest a natural daily flow (Morning / Afternoon / Evening) and mention each place's ticket price in EGP.
4. End with the exact Total Estimated Trip Cost ({estimated_total} EGP) as provided below.
5. NEVER mention internal technical terms (such as itinerary, database, JSON, context, or recommender) and NEVER apologize about missing data.

Personalized {num_days}-Day Plan for {location_label}:
{schedule_context}
"""

    messages = [{"role": "system", "content": system_prompt}]
    for msg in req.history[-4:]:
        if msg.role in ("user", "assistant"):
            messages.append({"role": msg.role, "content": msg.content})
    messages.append({"role": "user", "content": req.message})

    # التبديل التلقائي: لو مرفوع على Hugging Face ومعاه مفتاح Groq يشتغل سحابي، ولو لوكال يشتغل بـ Ollama
    groq_api_key = os.getenv("GROQ_API_KEY", "").strip()

    try:
        if groq_api_key:
            groq_resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {groq_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": messages,
                    "temperature": 0.2,
                    "top_p": 0.85,
                    "max_tokens": 700,
                },
                timeout=20,
            )
            groq_resp.raise_for_status()
            bot_reply = groq_resp.json()["choices"][0]["message"]["content"]
        else:
            response = ollama_client.chat(
                model=OLLAMA_MODEL,
                messages=messages,
                keep_alive="30m",
                options={
                    "temperature": 0.2,
                    "top_p": 0.85,
                    "repeat_penalty": 1.1,
                    "num_ctx": 1536,
                    "num_predict": 500,
                },
            )
            bot_reply = response.message.content
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"LLM Service is not reachable. Error: {e}",
        )

    return {
        "reply": bot_reply,
        "detected_location": location_label,
        "detected_visit_mode": visit_mode,
        "recommender_engine": "Two-Tower Neural Network" if recommender.is_ready else "Rating Fallback",
        "trip_days": num_days,
        "estimated_total_egp": estimated_total,
        "itinerary": itinerary,
        "suggested_places": all_assigned_places,
    }