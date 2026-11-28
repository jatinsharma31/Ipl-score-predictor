

import streamlit as st
import pandas as pd
import joblib
import os

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="IPL Analytics | Score Predictor",
    page_icon="🏏",
    layout="wide"
)

MODEL_PATH = "models/best_model.pkl"
DATA_PATH = "data/processed/ipl_training_data.csv"


# ---------------- LOAD MODEL AND DATA ----------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)



@st.cache_data
def load_teams():
    df = pd.read_csv(
        DATA_PATH,
        usecols=["batting_team", "bowling_team"]
    )

    teams = sorted(
        set(df["batting_team"].dropna().unique())
        | set(df["bowling_team"].dropna().unique())
    )

    return teams

@st.cache_resource
def load_metrics():
    return joblib.load("models/model_metrics.pkl")

@st.cache_data
def load_feature_importance():
    return joblib.load("models/feature_importance.pkl")



model = load_model()
teams = load_teams()
metrics_data = load_metrics()
feature_importance = load_feature_importance()


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101522 0%, #171d2b 100%);
    color: #ffffff;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

.hero {
    background: linear-gradient(110deg, #202b45, #30204c);
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #39445d;
    margin-bottom: 25px;
}

.hero h1 {
    color: #ffffff;
    font-size: 38px;
    margin-bottom: 8px;
}

.hero p {
    color: #c5cce0;
    font-size: 16px;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: #ffbd45;
    margin-top: 20px;
    margin-bottom: 15px;
}

.result-card {
    background: linear-gradient(135deg, #263a5a, #392d59);
    border: 1px solid #53658a;
    padding: 25px;
    border-radius: 16px;
    text-align: center;
}

.result-label {
    color: #c5cce0;
    font-size: 15px;
}

.result-number {
    color: #ffbd45;
    font-size: 42px;
    font-weight: 800;
    margin-top: 8px;
}

.info-card {
    background: #202a3c;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #35425a;
}

div[data-testid="stButton"] button {
    background: linear-gradient(90deg, #f5a623, #ffca57);
    color: #171717;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 48px;
}

div[data-testid="stButton"] button:hover {
    background: #ffd477;
    color: #171717;
    border: none;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>🏏 IPL SCORE PREDICTOR</h1>
    <p>
        Machine Learning powered cricket analytics.
        Predict the final innings score using match conditions and team information.
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------- TEAM SELECTION ----------------

st.markdown(
    '<div class="section-title">🏟️ Match Information</div>',
    unsafe_allow_html=True
)

team_col1, team_col2 = st.columns(2)

with team_col1:
    batting_team = st.selectbox(
        "Batting Team",
        teams
    )

with team_col2:
    bowling_options = [
        team for team in teams if team != batting_team
    ]

    bowling_team = st.selectbox(
        "Bowling Team",
        bowling_options
    )


# ---------------- MATCH SITUATION ----------------

st.markdown(
    '<div class="section-title">📊 Current Match Situation</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:
    innings = st.selectbox(
        "Innings",
        [1, 2],
        format_func=lambda x: (
            "1st Innings" if x == 1 else "2nd Innings"
        )
    )

    over_number = st.number_input(
        "Current Over",
        min_value=5,
        max_value=20,
        value=10,
        step=1
    )

    current_score = st.number_input(
        "Current Score",
        min_value=0,
        max_value=300,
        value=85,
        step=1
    )

    wickets_lost = st.number_input(
        "Wickets Lost",
        min_value=0,
        max_value=10,
        value=2,
        step=1
    )

with col2:
    current_run_rate = st.number_input(
        "Current Run Rate",
        min_value=0.0,
        max_value=30.0,
        value=8.5,
        step=0.1
    )

    last_5_over_runs = st.number_input(
        "Runs in Last 5 Overs",
        min_value=0,
        max_value=150,
        value=42,
        step=1
    )

    last_5_over_wickets = st.number_input(
        "Wickets in Last 5 Overs",
        min_value=0,
        max_value=10,
        value=1,
        step=1
    )


# ---------------- PREDICTION ----------------

st.markdown("---")

if st.button("🚀  PREDICT FINAL SCORE", use_container_width=True):

    if last_5_over_wickets > wickets_lost:
        st.error(
            "Last 5 overs wickets cannot exceed total wickets lost."
        )

    else:
        input_data = pd.DataFrame([{
            "innings": innings,
            "over_number": over_number,
            "current_score": current_score,
            "wickets_lost": wickets_lost,
            "current_run_rate": current_run_rate,
            "last_5_over_runs": last_5_over_runs,
            "last_5_over_wickets": last_5_over_wickets,
            "batting_team": batting_team,
            "bowling_team": bowling_team
        }])

        prediction = model.predict(input_data)[0]

        predicted_score = max(
            current_score,
            round(prediction)
        )

        additional_runs = predicted_score - current_score

        st.markdown(
            '<div class="section-title">🏆 Prediction Results</div>',
            unsafe_allow_html=True
        )

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">Predicted Final Score</div>
                <div class="result-number">{predicted_score}</div>
                <div class="result-label">Runs</div>
            </div>
            """, unsafe_allow_html=True)

        with result_col2:
            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">Additional Runs Projected</div>
                <div class="result-number">{additional_runs}</div>
                <div class="result-label">Runs</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown(f"""
        <div class="info-card">
            <b>Match:</b> {batting_team} vs {bowling_team}<br><br>
            <b>Current Score:</b> {current_score}/{wickets_lost}<br><br>
            <b>Current Over:</b> {over_number}<br><br>
            <b>Run Rate:</b> {current_run_rate}
        </div>
        """, unsafe_allow_html=True)

                # Score projection visualization
        st.markdown(
            '<div class="section-title">📈 Score Projection</div>',
            unsafe_allow_html=True
        )

        progress = min(current_score / predicted_score, 1.0) if predicted_score > 0 else 0

        st.progress(progress)

        st.write(
            f"**Current Score:** {current_score} runs "
            f"→ **Projected Final Score:** {predicted_score} runs"
        )

        st.caption(
            "The progress bar represents current runs as a proportion "
            "of the predicted final score. This is a model projection, "
            "not a live match feed."
        )

# ---------------- MODEL PERFORMANCE ----------------

st.markdown("---")

st.markdown(
    '<div class="section-title">📊 Model Performance</div>',
    unsafe_allow_html=True
)

st.write(
    f"Selected Model: **{metrics_data['best_model_name']}**"
)

results = metrics_data["results"]

linear_col, rf_col = st.columns(2)

with linear_col:
    st.markdown("### Linear Regression")
    st.metric("MAE", f"{results['Linear Regression']['MAE']:.2f} runs")
    st.metric("RMSE", f"{results['Linear Regression']['RMSE']:.2f}")
    st.metric("R² Score", f"{results['Linear Regression']['R2 Score']:.3f}")

with rf_col:
    st.markdown("### Random Forest")
    st.metric("MAE", f"{results['Random Forest']['MAE']:.2f} runs")
    st.metric("RMSE", f"{results['Random Forest']['RMSE']:.2f}")
    st.metric("R² Score", f"{results['Random Forest']['R2 Score']:.3f}")


# ---------------- FEATURE IMPORTANCE ----------------

st.markdown("---")

st.markdown(
    '<div class="section-title">🔍 What Influences the Prediction?</div>',
    unsafe_allow_html=True
)

st.write(
    "The chart shows the relative feature importance "
    "within the Random Forest model."
)

chart_data = feature_importance.copy()

# Make feature names easier to read
chart_data = feature_importance.copy()

chart_data["Feature"] = (
    chart_data["Feature"]
    .str.replace("numeric__", "", regex=False)
    .str.replace("categorical__", "", regex=False)
    .str.replace("batting_team_", "Batting Team: ", regex=False)
    .str.replace("bowling_team_", "Bowling Team: ", regex=False)
)

chart_data = chart_data.nlargest(
    10, "Importance"
).sort_values("Importance", ascending=True)

st.bar_chart(
    chart_data,
    x="Feature",
    y="Importance",
    height=450
)

st.caption(
    "Feature importance indicates relative model influence. "
    "It does not establish causation."
)

# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    "<center>IPL Score Predictor | Python • Pandas • "
    "Scikit-learn • Streamlit</center>",
    unsafe_allow_html=True
)
