from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

from Recommendation_System.backend_model_files.recommender_service import get_recommendations

from Tourism_Trend_Detector.analysis import run_all_analysis


app = FastAPI(title="Travel Planner AI API")


# =====================================
# REQUEST MODEL
# =====================================

class RecommendationRequest(BaseModel):
    mode: str
    type: str
    country: str
    user_id: Optional[int] = None
    top_n: int = 10


# =====================================
# STORE ANALYSIS RESULTS
# =====================================

analysis_results = None


@app.on_event("startup")
def startup():

    global analysis_results

    try:
        analysis_results = run_all_analysis()
        print("Tourism Analysis Loaded Successfully")

    except Exception as e:
        print("Tourism Analysis Error:", e)


# =====================================
# 1. RECOMMENDATION API
# =====================================

@app.post("/recommendations/")
def recommendations(data: RecommendationRequest):

    try:
        result = get_recommendations(
            mode=data.mode,
            type=data.type,
            country=data.country,
            user_id=data.user_id,
            top_n=data.top_n
        )

        return {
            "success": True,
            "count": len(result),
            "recommendations": result
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# =====================================
# 2. ALL TOURISM ANALYSIS
# =====================================

@app.get("/analysis/")
def get_all_analysis():

    if analysis_results is None:
        raise HTTPException(
            status_code=503,
            detail="Analysis results are not available"
        )

    return {
        "success": True,
        "data": analysis_results
    }


# =====================================
# 3. DESTINATION ANALYSIS
# =====================================

@app.get("/analysis/destinations/")
def get_destinations():

    if analysis_results is None:
        raise HTTPException(503, "Analysis not available")

    return {
        "success": True,
        "data": analysis_results["destination_analysis"]
    }


# =====================================
# 4. ATTRACTION ANALYSIS
# =====================================

@app.get("/analysis/attractions/")
def get_attractions():

    if analysis_results is None:
        raise HTTPException(503, "Analysis not available")

    return {
        "success": True,
        "data": analysis_results["attraction_analysis"]
    }


# =====================================
# 5. SEASONALITY ANALYSIS
# =====================================

@app.get("/analysis/seasonality/")
def get_seasonality():

    if analysis_results is None:
        raise HTTPException(503, "Analysis not available")

    return {
        "success": True,
        "data": analysis_results["seasonality"]
    }


# =====================================
# 6. FORECAST ANALYSIS
# =====================================

@app.get("/analysis/forecast/")
def get_forecast():

    if analysis_results is None:
        raise HTTPException(503, "Analysis not available")

    return {
        "success": True,
        "data": analysis_results["forecast"]
    }
