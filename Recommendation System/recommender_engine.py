import os
import re
import numpy as np
import pandas as pd

MODEL_PATH = "two_tower_model.keras"

VISIT_MODE_MAP = {
    "solo": 1,
    "couple": 2,
    "family": 3,
    "friends": 4,
    "business": 5,
}


def detect_visit_mode_from_text(text: str, explicit_mode: str | None = None) -> str:
    if explicit_mode:
        return explicit_mode.strip().capitalize()

    t = text.lower()
    if re.search(r"عيلتي|عائلتي|أسرتي|اسرتي|اولادي|أولادي|اطفال|أطفال|family|kids", t):
        return "Family"
    if re.search(r"خطيبتي|مراتي|زوجتي|جوزي|زوجي|شهر عسل|couple|honeymoon|wife|husband", t):
        return "Couple"
    if re.search(r"صحابي|أصحابي|اصحابي|شلة|friends|group", t):
        return "Friends"
    if re.search(r"شغل|عمل|مؤتمر|بيزنس|business|work", t):
        return "Business"
    return "Solo"


class TwoTowerRecommender:
    def __init__(self, attractions_df: pd.DataFrame):
        self.df = attractions_df.copy().reset_index(drop=True)
        self.model = None
        self.is_ready = False
        self._load_model()

    def _load_model(self):
        if not os.path.exists(MODEL_PATH):
            print(f"[Recommender] {MODEL_PATH} not found. Using Rating-Fallback mode.")
            return

        try:
            import tensorflow as tf

            self.model = tf.keras.models.load_model(MODEL_PATH, compile=False)
            self.is_ready = True
            input_names = [inp.name.split(":")[0] for inp in self.model.inputs]
            print(f"[Recommender] Loaded {MODEL_PATH} successfully! Inputs: {input_names}")
        except Exception as e:
            print(f"[Recommender] Error loading {MODEL_PATH}: {e}")
            self.is_ready = False

    def _build_batch_inputs(
        self,
        candidates: pd.DataFrame,
        visit_mode: str,
        user_country: str,
        user_city: str,
        user_id: int = 1,
    ):
        n = len(candidates)
        mode_id = VISIT_MODE_MAP.get(visit_mode.lower(), 1)

        attr_ids = pd.to_numeric(candidates["attraction_id"], errors="coerce").fillna(1).astype(np.int32).to_numpy()
        type_col = "attracion_type" if "attracion_type" in candidates.columns else "attraction_type"
        type_ids = pd.to_numeric(candidates[type_col], errors="coerce").fillna(1).astype(np.int32).to_numpy()
        ratings = pd.to_numeric(candidates["attraction_rating"], errors="coerce").fillna(4.3).astype(np.float32).to_numpy()

        if len(self.model.inputs) > 1 or isinstance(self.model.input, dict):
            batch_dict = {}
            for inp in self.model.inputs:
                clean_name = inp.name.split(":")[0].lower()
                is_string = inp.dtype.name == "string"

                if is_string:
                    if "mode" in clean_name:
                        arr = np.full((n, 1), visit_mode, dtype=object)
                    elif "user" in clean_name and "country" in clean_name:
                        arr = np.full((n, 1), user_country, dtype=object)
                    elif "user" in clean_name and "city" in clean_name:
                        arr = np.full((n, 1), user_city, dtype=object)
                    elif "country" in clean_name:
                        arr = candidates["attraction_country"].fillna("Unknown").astype(str).to_numpy().reshape(n, 1)
                    elif "city" in clean_name:
                        arr = candidates["attraction_city"].fillna("Unknown").astype(str).to_numpy().reshape(n, 1)
                    elif "type" in clean_name:
                        arr = candidates[type_col].fillna("General").astype(str).to_numpy().reshape(n, 1)
                    else:
                        arr = candidates["attraction_name"].fillna("Unknown").astype(str).to_numpy().reshape(n, 1)
                else:
                    dtype = np.float32 if "float" in inp.dtype.name else np.int32
                    if "user" in clean_name and "id" in clean_name:
                        arr = np.full((n, 1), user_id, dtype=dtype)
                    elif "attraction" in clean_name and "id" in clean_name:
                        arr = attr_ids.astype(dtype).reshape(n, 1)
                    elif "mode" in clean_name:
                        arr = np.full((n, 1), mode_id, dtype=dtype)
                    elif "type" in clean_name:
                        arr = type_ids.astype(dtype).reshape(n, 1)
                    elif "rating" in clean_name:
                        arr = ratings.astype(dtype).reshape(n, 1)
                    else:
                        arr = np.ones((n, 1), dtype=dtype)

                batch_dict[inp.name.split(":")[0]] = arr

            return batch_dict if isinstance(self.model.input, dict) else list(batch_dict.values())

        feat_dim = self.model.input_shape[-1]
        X = np.zeros((n, feat_dim), dtype=np.float32)
        if feat_dim >= 1:
            X[:, 0] = float(mode_id)
        if feat_dim >= 2:
            X[:, 1] = type_ids.astype(np.float32)
        if feat_dim >= 3:
            X[:, 2] = ratings
        return X

    def rank_places(
        self,
        candidate_df: pd.DataFrame,
        visit_mode: str = "Solo",
        user_country: str = "Egypt",
        user_city: str = "Cairo",
        user_id: int = 1,
        top_k: int = 9,
    ) -> pd.DataFrame:
        if candidate_df.empty:
            return candidate_df

        scored_df = candidate_df.copy().reset_index(drop=True)

        if self.is_ready and self.model is not None:
            try:
                model_inputs = self._build_batch_inputs(
                    candidates=scored_df,
                    visit_mode=visit_mode,
                    user_country=user_country,
                    user_city=user_city,
                    user_id=user_id,
                )
                preds = self.model.predict(model_inputs, verbose=0).reshape(-1)
                scored_df["recommendation_score"] = np.round(preds.astype(float), 4)
                return scored_df.sort_values(
                    by=["recommendation_score", "attraction_rating"],
                    ascending=[False, False],
                ).head(top_k)
            except Exception as e:
                print(f"[Recommender] Inference fallback triggered: {e}")

        scored_df["recommendation_score"] = (scored_df["attraction_rating"] / 5.0).round(4)
        return scored_df.sort_values(by="attraction_rating", ascending=False).head(top_k)