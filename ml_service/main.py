from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

from Recommendation_System.backend_model_files.recommender_service import get_recommendations

app = FastAPI()


class RecommendationRequest(BaseModel):
    mode: str
    type: str
    country: str
    user_id: Optional[int] = None
    top_n: int = 10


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
        raise HTTPException(status_code=500, detail=str(e))