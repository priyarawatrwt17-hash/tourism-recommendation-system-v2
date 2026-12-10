import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from huggingface_hub import hf_hub_download

# ------------------------------------------------------------
# Tourism Recommendation System | Streamlit application
# Required files in the same folder:
# tourism_cleaned.csv, regression_model.pkl,
# visitmode_classifier.pkl, similarity_matrix.pkl
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Tourism Recommendation System",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main {background-color: #f7f9fc;}
    .block-container {padding-top: 1.8rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: white; padding: 16px; border-radius: 12px;
        border: 1px solid #e8edf4;
    }
    .hero {
        padding: 24px; border-radius: 16px; color: white;
        background: linear-gradient(115deg, #123b5d, #168b83);
        margin-bottom: 20px;
    }
    .muted {color: #64748b;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "tourism_cleaned_fixed.csv")
    
@st.cache_resource
def load_models():

    # Download trained models from Hugging Face
    reg_path = hf_hub_download(
        repo_id="Priya88123/tourism-recommendation-models",
        filename="regression_model.pkl"
    )

    clf_path = hf_hub_download(
        repo_id="Priya88123/tourism-recommendation-models",
        filename="visitmode_classifier.pkl"
    )

    # Load downloaded models
    reg_model = joblib.load(reg_path)
    classifier_bundle = joblib.load(clf_path)

    # Handle classifier bundle
    if isinstance(classifier_bundle, dict) and "model" in classifier_bundle:
        clf_model = classifier_bundle["model"]
        classifier_features = classifier_bundle.get("features", [])
    else:
        clf_model = classifier_bundle
        classifier_features = [
            "VisitYear",
            "VisitMonth",
            "AttractionTypeId",
            "UserVisitCount",
            "AttractionPopularity"
        ]

    # Keep similarity matrix locally
    similarity = pd.read_pickle(
        BASE_DIR / "similarity_matrix.pkl"
    )

    return reg_model, clf_model, classifier_features, similarity

def numeric_column(data, preferred, fallback=None, default=0):
    if preferred in data.columns:
        return pd.to_numeric(data[preferred], errors="coerce").fillna(default)
    if fallback and fallback in data.columns:
        return pd.to_numeric(data[fallback], errors="coerce").fillna(default)
    return pd.Series([default] * len(data), index=data.index)


def get_recommendations(attraction_id, similarity, data, n=5):
    """Return the most similar attractions for the selected attraction."""
    key = attraction_id
    if key not in similarity.index:
        # Handle IDs loaded as strings in one file and integers in another.
        matches = [idx for idx in similarity.index if str(idx) == str(attraction_id)]
        if not matches:
            return pd.DataFrame()
        key = matches[0]

    scores = pd.to_numeric(similarity.loc[key], errors="coerce").dropna()
    scores = scores.drop(labels=[key], errors="ignore").nlargest(n)
    if scores.empty:
        return pd.DataFrame()

    result = pd.DataFrame({
        "AttractionId": scores.index,
        "Similarity": scores.values
    })
    result["AttractionId"] = result["AttractionId"].astype(str)
    lookup = data.copy()
    lookup["AttractionId"] = lookup["AttractionId"].astype(str)
    details = lookup.drop_duplicates("AttractionId")
    result = result.merge(details, on="AttractionId", how="left")
    return result


# Load project assets
try:
    df = load_data()
    reg_model, clf_model, clf_features, similarity_df = load_models()
except Exception as exc:
    st.error("The application could not load its project files.")
    st.markdown(
        "Keep **app.py** and these four files together in one folder: "
        "`tourism_cleaned.csv`, `regression_model.pkl`, "
        "`visitmode_classifier.pkl`, and `similarity_matrix.pkl`."
    )
    st.code(str(exc))
    st.stop()

# Basic schema validation
required = {"AttractionId", "Attraction"}
missing = required - set(df.columns)
if missing:
    st.error(f"The cleaned CSV is missing required columns: {', '.join(sorted(missing))}")
    st.stop()

# Ensure useful numeric fields are available even if optional columns are absent.
if "AttractionTypeId" not in df.columns:
    df["AttractionTypeId"] = 0
if "VisitYear" not in df.columns:
    df["VisitYear"] = 0
if "VisitMonth" not in df.columns:
    df["VisitMonth"] = 1

popularity_series = numeric_column(
    df, "AttractionPopularity", "AttractionPopularity_Scaled", 0
)
visit_count_series = numeric_column(
    df, "UserVisitCount", "UserVisitCount_Scaled", 1
)

# Header
st.markdown("""
<div class="hero">
  <h1 style="margin:0;">🌍 Tourism Recommendation System</h1>
  <p style="margin:8px 0 0 0;font-size:1.05rem;">
    Discover attractions, explore tourism patterns, and get visit suggestions
    using data-driven recommendations.
  </p>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Navigate",
    ["Plan My Visit", "Tourism Insights", "About the Project"]
)

if page == "Plan My Visit":
    st.subheader("Plan your visit")
    st.caption("Choose an attraction as your starting point and enter your travel details.")

    attractions = (
        df[["AttractionId", "Attraction"]]
        .dropna(subset=["Attraction"])
        .drop_duplicates()
        .sort_values("Attraction")
    )
    attraction_options = {
        f"{row.Attraction} (ID: {row.AttractionId})": row.AttractionId
        for row in attractions.itertuples(index=False)
    }
    if not attraction_options:
        st.warning("No attraction records are available in the cleaned dataset.")
        st.stop()

    left, right = st.columns(2)
    with left:
        selected_label = st.selectbox("Starting attraction", list(attraction_options))
        selected_id = attraction_options[selected_label]
        visit_year = st.number_input(
            "Planned visit year", min_value=2000, max_value=2100,
            value=int(pd.to_numeric(df["VisitYear"], errors="coerce").dropna().median())
            if pd.to_numeric(df["VisitYear"], errors="coerce").notna().any() else 2026
        )
        visit_month = st.selectbox("Planned visit month", list(range(1, 13)), index=0)
    with right:
        type_ids = sorted(pd.to_numeric(df["AttractionTypeId"], errors="coerce").dropna().unique().tolist())
        selected_type = st.selectbox("Attraction type ID", type_ids or [0])
        user_visits = st.number_input("Your previous visit count", min_value=0, max_value=1000, value=1)

    if st.button("Generate my travel suggestions", type="primary", use_container_width=True):
        # Estimate popularity for the chosen attraction type from the cleaned data.
        type_rows = df[pd.to_numeric(df["AttractionTypeId"], errors="coerce") == selected_type]
        if type_rows.empty:
            type_rows = df
        type_popularity = float(
            numeric_column(type_rows, "AttractionPopularity",
                           "AttractionPopularity_Scaled", 0).mean()
        )

        model_inputs = {
            "VisitYear": visit_year,
            "VisitMonth": visit_month,
            "AttractionTypeId": selected_type,
            "UserVisitCount": user_visits,
            "AttractionPopularity": type_popularity
        }

        try:
            input_frame = pd.DataFrame([model_inputs])[clf_features]
            predicted_mode = clf_model.predict(input_frame)[0]
            st.success(f"Predicted visit mode: **{predicted_mode}**")
        except Exception as exc:
            st.warning(
                "Visit-mode prediction could not be generated from the saved model. "
                "Check that the classifier's saved feature names match the training features."
            )
            st.caption(str(exc))

        # The notebook's regression model was trained with VisitModeId as
        # an additional feature. Use the predicted visit mode to retrieve its ID.
        try:
            if "VisitModeId" not in df.columns or "VisitMode" not in df.columns:
                raise ValueError(
                    "The cleaned CSV needs VisitModeId and VisitMode columns "
                    "to supply the regression model's sixth feature."
                )
            mode_lookup = (
                df[["VisitMode", "VisitModeId"]]
                .dropna()
                .drop_duplicates()
                .set_index("VisitMode")["VisitModeId"]
                .to_dict()
            )
            predicted_mode_id = mode_lookup.get(str(predicted_mode))
            if predicted_mode_id is None:
                raise ValueError("Could not map the predicted visit mode to VisitModeId.")

            reg_inputs = pd.DataFrame([{
                "VisitYear": visit_year,
                "VisitMonth": visit_month,
                "VisitModeId": predicted_mode_id,
                "AttractionTypeId": selected_type,
                "UserVisitCount": user_visits,
                "AttractionPopularity": type_popularity
            }])
            predicted_rating = float(reg_model.predict(reg_inputs)[0])
            predicted_rating = max(0.0, min(5.0, predicted_rating))
            st.metric("Estimated attraction rating", f"{predicted_rating:.2f} / 5")
        except Exception as exc:
            st.info("Rating estimate is unavailable with the current saved regression model.")
            st.caption(str(exc))

        recommendations = get_recommendations(
            selected_id, similarity_df, df, n=5
        )
        st.markdown("### Your top attraction recommendations")
        if recommendations.empty:
            st.info(
                "No matching recommendations were found for this attraction ID. "
                "Confirm that the similarity matrix uses AttractionId values."
            )
        else:
            for i, row in recommendations.reset_index(drop=True).iterrows():
                name = row.get("Attraction", "Attraction details unavailable")
                address = row.get("AttractionAddress", "")
                similarity_score = row.get("Similarity", 0)
                with st.container(border=True):
                    c1, c2 = st.columns([4, 1])
                    c1.markdown(f"**{i + 1}. {name}**")
                    if pd.notna(address) and str(address).strip():
                        c1.caption(str(address))
                    c2.metric("Similarity", f"{float(similarity_score):.2f}")

elif page == "Tourism Insights":
    st.subheader("Tourism insights")
    st.caption("Explore the patterns available in the cleaned tourism dataset.")

    total_records = len(df)
    total_attractions = df["AttractionId"].nunique()
    total_users = df["UserId"].nunique() if "UserId" in df.columns else None
    c1, c2, c3 = st.columns(3)
    c1.metric("Tourism records", f"{total_records:,}")
    c2.metric("Unique attractions", f"{total_attractions:,}")
    if total_users is not None:
        c3.metric("Unique users", f"{total_users:,}")

    if "Attraction" in df.columns:
        top_attractions = (
            df.groupby("Attraction")["AttractionId"]
            .count().sort_values(ascending=False).head(10)
        )
        st.markdown("#### Most frequently recorded attractions")
        st.bar_chart(top_attractions)

    if "VisitMode" in df.columns:
        mode_counts = df["VisitMode"].fillna("Unknown").value_counts()
        st.markdown("#### Visitor mode distribution")
        st.bar_chart(mode_counts)

    if "Rating" in df.columns:
        rating = pd.to_numeric(df["Rating"], errors="coerce").dropna()
        if not rating.empty:
            st.metric("Average recorded rating", f"{rating.mean():.2f} / 5")
            st.markdown("#### Rating distribution")
            st.bar_chart(rating.value_counts().sort_index())

    if "Country" in df.columns:
        country_counts = df["Country"].fillna("Unknown").value_counts().head(10)
        st.markdown("#### Top countries in the dataset")
        st.bar_chart(country_counts)

elif page == "About the Project":
    st.subheader("About this application")
    st.write(
        "This application demonstrates a tourism recommendation workflow "
        "using the cleaned tourism dataset, a collaborative-filtering "
        "similarity matrix, a visit-mode classification model, and a rating "
        "regression model."
    )
    st.markdown("""
    **Core components**
    - Collaborative filtering: ranks attractions similar to the selected attraction.
    - Classification: predicts a likely visit mode from the supplied visit features.
    - Regression: estimates an attraction rating from the model inputs.
    - Tourism insights: summarizes patterns in the cleaned dataset.

    **Model limitations**
    - Predictions are estimates based on the available historical dataset.
    - The visit-mode classifier should be interpreted with its measured test accuracy.
    - Recommendation quality depends on the coverage and quality of the user-item ratings.
    """)
    st.caption("Academic project demonstration.")
