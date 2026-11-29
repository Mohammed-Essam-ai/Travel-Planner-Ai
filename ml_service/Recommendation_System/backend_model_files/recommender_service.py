import os
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

user_model = tf.keras.models.load_model(os.path.join(BASE_DIR, "user_model.keras"))
artifacts = joblib.load(os.path.join(BASE_DIR, "trip_recommender_artifacts.joblib"))

V_m = artifacts["V_m"]
geo_df = artifacts["geo_df"]
scalerUser = artifacts["scalerUser"]
scalerTarget = artifacts["scalerTarget"]
user_feature_columns = artifacts["user_feature_columns"]
all_types = artifacts["all_types"]
user_type_pref = artifacts["user_type_pref"]
Mo_de = artifacts["Mo_de"]
full_type_df = artifacts["full_type_df"]

def get_recommendations(mode, type, country, user_id=None, top_n=10):
    if isinstance(mode, int) or (isinstance(mode, str) and mode.strip().isdigit()):
        mode_id = int(str(mode).strip())
    else:
        matched = Mo_de.loc[
            Mo_de["VisitMode"].astype(str).str.lower() == str(mode).strip().lower(),
            "VisitModeId"
        ]
        mode_id = int(matched.iloc[0]) if len(matched) > 0 else 0

    if isinstance(type, (list, tuple, set)):
        type_list = list(type)
    elif isinstance(type, str) and "," in type:
        type_list = [item.strip() for item in type.split(",") if item.strip()]
    else:
        type_list = [type]

    resolved_types = []
    for t in type_list:
        if isinstance(t, int) or (isinstance(t, str) and t.strip().isdigit()):
            resolved_types.append(int(str(t).strip()))
        else:
            matched_t = full_type_df.loc[
                full_type_df["AttractionType"].astype(str).str.lower() == str(t).strip().lower(),
                "AttractionTypeId"
            ]
            if len(matched_t) > 0:
                resolved_types.append(int(matched_t.iloc[0]))

    if isinstance(country, int) or (isinstance(country, str) and country.strip().isdigit()):
        mask = geo_df["CountryId"] == int(str(country).strip())
    else:
        mask = geo_df["Country"].astype(str).str.lower() == str(country).strip().lower()

    valid_indices = np.where(mask)[0]
    if len(valid_indices) == 0:
        return []

    u_row = pd.DataFrame(0.0, index=[0], columns=user_feature_columns)
    if user_id is not None and user_id in user_type_pref.index:
        for t_id in all_types:
            u_row[f"type_{t_id}"] = float(user_type_pref.loc[user_id, t_id])

    for t_id in resolved_types:
        col = f"type_{t_id}"
        if col in u_row.columns:
            u_row[col] = 5.0

    mode_col = f"mode_{mode_id}"
    if mode_col in u_row.columns:
        u_row[mode_col] = 1.0

    v_u = user_model.predict(scalerUser.transform(u_row.values), verbose=0)
    raw_scores = np.matmul(V_m[valid_indices], v_u.T)

    candidates = geo_df.iloc[valid_indices].copy()
    candidates["Predicted_Rating"] = np.clip(
        scalerTarget.inverse_transform(raw_scores).flatten(), 1.0, 5.0
    )

    top_candidates = candidates.sort_values(by="Predicted_Rating", ascending=False).head(top_n)

    return [
        {
            "attraction_id": int(row["AttractionId"]),
            "rating": round(float(row["Predicted_Rating"]), 2)
        }
        for _, row in top_candidates.iterrows()
    ]