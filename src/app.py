
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Titanic Ocean Explorer",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_titanic_model.pkl"
DATA_PATH = BASE_DIR / "data" / "cleaned_titanic.csv"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


model = load_model()
df = load_data()


# ==========================================
# PROFESSIONAL CSS DESIGN
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #F3F6F9;
    color: #183344;
    font-family: 'Inter', sans-serif;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* MAIN TEXT */

h1, h2, h3, h4 {
    color: #17384B !important;
    font-weight: 700 !important;
}

p, li, label {
    color: #344D5E;
}

.stMarkdown p {
    color: #344D5E;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #16384B;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] hr {
    border-color: #426276;
}

/* HERO SECTION */

.hero {
    background: linear-gradient(115deg, #153D52, #187C83);
    border-radius: 22px;
    padding: 38px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 8px 25px rgba(20, 55, 75, 0.15);
}

.hero h1 {
    color: white !important;
    font-size: 36px;
    margin-bottom: 10px;
}

.hero p {
    color: #E8F5F5 !important;
    font-size: 16px;
}

.hero-icon {
    font-size: 55px;
}

/* CARDS */

.info-card {
    background: white;
    border: 1px solid #DFE7ED;
    border-radius: 17px;
    padding: 23px;
    min-height: 135px;
    box-shadow: 0 3px 12px rgba(20, 50, 70, 0.05);
}

.info-card h3 {
    color: #187C83 !important;
    margin-bottom: 8px;
}

.info-card p {
    color: #425B6C !important;
}

/* METRICS */

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #DFE7ED;
    padding: 17px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #496173 !important;
}

[data-testid="stMetricValue"] {
    color: #147D83 !important;
}

/* INPUTS */

[data-testid="stWidgetLabel"] p {
    color: #203D50 !important;
    font-weight: 600 !important;
}

div[data-baseweb="select"] > div {
    background: white !important;
    border-color: #CAD7E0 !important;
}

div[data-baseweb="select"] span {
    color: #17384B !important;
}

input {
    color: #17384B !important;
    background: white !important;
}

/* FORM */

div[data-testid="stForm"] {
    background: white;
    padding: 25px;
    border: 1px solid #DFE7ED;
    border-radius: 18px;
}

/* BUTTON */

.stButton > button,
.stFormSubmitButton > button {
    background: #14877F !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    height: 48px;
    width: 100%;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #0D6865 !important;
    color: white !important;
}

/* PREDICTION RESULT */

.result-card {
    background: white;
    border-radius: 18px;
    padding: 28px;
    text-align: center;
    border: 2px solid #14877F;
    margin-top: 20px;
}

.result-card h1 {
    color: #147D83 !important;
}

.result-negative {
    border-color: #D97757;
}

.result-negative h1 {
    color: #C45B42 !important;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #728695;
    border-top: 1px solid #DCE5EB;
    margin-top: 40px;
    padding: 20px;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown("# 🚢 TITANIC")
st.sidebar.markdown("### OCEAN EXPLORER")
st.sidebar.caption("INTERACTIVE SURVIVAL ANALYSIS")

st.sidebar.divider()

page = st.sidebar.radio(
    "EXPLORE",
    [
        "Home",
        "Survival Simulator",
        "Insights",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("**Project Information**")
st.sidebar.caption("Machine Learning Application")
st.sidebar.caption("Python | Scikit-learn | Streamlit")


# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":

    st.markdown("""
    <div class="hero">
        <div class="hero-icon">🚢</div>
        <h1>TITANIC OCEAN EXPLORER</h1>
        <p>Discover the story behind the Titanic.
        Explore passenger survival patterns and experience
        machine learning predictions.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## Welcome Aboard!")

    st.write(
        "Step into the history of the Titanic through data science. "
        "This application analyzes passenger information and uses "
        "machine learning to estimate survival outcomes."
    )

    st.write("")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Passenger Records", "891")

    with c2:
        st.metric("Algorithms Compared", "3")

    with c3:
        st.metric("Best Model Accuracy", "82.68%")

    st.markdown("")

    st.markdown("## Explore the Experience")

    a, b = st.columns(2)

    with a:
        st.markdown("""
        <div class="info-card">
            <h3>⚓ Survival Simulator</h3>
            <p>Enter passenger details and discover
            the model's predicted survival outcome.</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="info-card">
            <h3>📊 Passenger Insights</h3>
            <p>Explore meaningful patterns related to
            passenger class, gender and survival.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    st.info(
        "Select Survival Simulator from the sidebar "
        "to start predicting passenger survival."
    )


# ==========================================
# SURVIVAL SIMULATOR
# ==========================================

elif page == "Survival Simulator":

    st.markdown("""
    <div class="hero">
        <div class="hero-icon">⚓</div>
        <h1>Passenger Survival Simulator</h1>
        <p>Enter passenger details to generate a machine learning prediction.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## Passenger Information")

    with st.form("passenger_form"):

        col1, col2 = st.columns(2)

        with col1:

            pclass = st.selectbox(
                "Passenger Class",
                [1, 2, 3],
                format_func=lambda x: {
                    1: "First Class",
                    2: "Second Class",
                    3: "Third Class"
                }[x]
            )

            sex = st.selectbox(
                "Gender",
                ["male", "female"]
            )

            age = st.slider(
                "Age",
                1, 80, 25
            )

            sibsp = st.number_input(
                "Siblings / Spouses Aboard",
                0, 8, 0
            )

        with col2:

            parch = st.number_input(
                "Parents / Children Aboard",
                0, 6, 0
            )

            fare = st.number_input(
                "Ticket Fare",
                min_value=0.0,
                max_value=600.0,
                value=32.0
            )

            embarked = st.selectbox(
                "Port of Embarkation",
                ["S", "C", "Q"],
                format_func=lambda x: {
                    "S": "Southampton",
                    "C": "Cherbourg",
                    "Q": "Queenstown"
                }[x]
            )

            title = st.selectbox(
                "Passenger Title",
                ["Mr", "Miss", "Mrs", "Master", "Rare"]
            )

        submitted = st.form_submit_button(
            "🚢 PREDICT SURVIVAL"
        )

    if submitted:

        passenger = pd.DataFrame([{
            "Pclass": pclass,
            "Sex": sex,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Fare": fare,
            "Embarked": embarked,
            "Title": title
        }])

        prediction = model.predict(passenger)[0]
        probability = model.predict_proba(passenger)[0][1]

        st.markdown("## Prediction Result")

        if prediction == 1:

            st.markdown(f"""
            <div class="result-card">
                <h1>🟢 SURVIVED</h1>
                <h3>Survival Probability: {probability:.2%}</h3>
                <p>The model predicts a survival outcome
                for this passenger.</p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown(f"""
            <div class="result-card result-negative">
                <h1>🔴 NOT SURVIVED</h1>
                <h3>Survival Probability: {probability:.2%}</h3>
                <p>The model predicts a non-survival outcome
                for this passenger.</p>
            </div>
            """, unsafe_allow_html=True)

        st.caption(
            "This is an estimated model prediction, "
            "not a guarantee or a historical fact."
        )


# ==========================================
# INSIGHTS PAGE
# ==========================================

elif page == "Insights":

    st.markdown("""
    <div class="hero">
        <div class="hero-icon">📊</div>
        <h1>Passenger Insights</h1>
        <p>Understand the important survival patterns
        hidden inside the Titanic dataset.</p>
    </div>
    """, unsafe_allow_html=True)

    total = len(df)
    survived = int(df["Survived"].sum())
    not_survived = total - survived
    survival_rate = survived / total * 100

    st.markdown("## Dataset Overview")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Total Passengers", f"{total:,}")

    with c2:
        st.metric("Survived", f"{survived:,}")

    with c3:
        st.metric("Survival Rate", f"{survival_rate:.2f}%")

    st.markdown("---")

    # SURVIVAL DISTRIBUTION DONUT CHART

    st.markdown("## Overall Survival Distribution")

    left, right = st.columns([1.1, 1])

    with left:

        fig, ax = plt.subplots(figsize=(6, 4))

        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        values = [survived, not_survived]
        labels = ["Survived", "Not Survived"]
        colors = ["#159D91", "#E17B60"]

        wedges, texts, autotexts = ax.pie(
            values,
            labels=labels,
            autopct="%1.1f%%",
            startangle=90,
            colors=colors,
            pctdistance=0.78,
            wedgeprops={
                "width": 0.38,
                "edgecolor": "white",
                "linewidth": 3
            },
            textprops={
                "fontsize": 11,
                "color": "#203D50"
            }
        )

        for t in autotexts:
            t.set_color("#17384B")
            t.set_fontweight("bold")

        ax.text(
            0, 0,
            f"{total}\nPassengers",
            ha="center",
            va="center",
            fontsize=15,
            fontweight="bold",
            color="#17384B"
        )

        ax.set_title(
            "Passenger Survival",
            fontsize=14,
            fontweight="bold",
            color="#17384B",
            pad=15
        )

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:

        st.markdown("### What does this show?")

        st.markdown(f"""
        <div class="info-card">
            <h3>🟢 {survived} Survived</h3>
            <p>{survived / total * 100:.2f}% of the passengers
            in the dataset survived.</p>
        </div>
        <br>
        <div class="info-card">
            <h3>🟠 {not_survived} Did Not Survive</h3>
            <p>{not_survived / total * 100:.2f}% of the passengers
            in the dataset did not survive.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # SURVIVAL BY GENDER

    st.markdown("## Survival by Gender")

    gender_rate = (
        df.groupby("Sex")["Survived"].mean() * 100
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    bars = ax.bar(
        ["Female", "Male"],
        [
            gender_rate.get("female", 0),
            gender_rate.get("male", 0)
        ],
        color=["#159D91", "#477DA1"],
        width=0.48
    )

    ax.set_ylim(0, 110)
    ax.set_ylabel("Survival Rate (%)", color="#344D5E")
    ax.set_title(
        "Survival Rate by Gender",
        fontsize=14,
        fontweight="bold",
        color="#17384B"
    )

    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#DCE5EB")
    ax.tick_params(colors="#344D5E")

    ax.grid(axis="y", alpha=0.2)

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 2,
            f"{height:.1f}%",
            ha="center",
            fontweight="bold",
            color="#17384B"
        )

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.caption(
        "This chart compares the percentage of male and female "
        "passengers who survived."
    )

    st.markdown("---")

    # SURVIVAL BY PASSENGER CLASS

    st.markdown("## Survival by Passenger Class")

    class_rate = (
        df.groupby("Pclass")["Survived"].mean() * 100
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    bars = ax.barh(
        ["First Class", "Second Class", "Third Class"],
        [
            class_rate.get(1, 0),
            class_rate.get(2, 0),
            class_rate.get(3, 0)
        ],
        color=["#D4A64D", "#159D91", "#477DA1"],
        height=0.5
    )

    ax.set_xlim(0, 110)
    ax.set_xlabel("Survival Rate (%)", color="#344D5E")
    ax.set_title(
        "Survival Rate by Passenger Class",
        fontsize=14,
        fontweight="bold",
        color="#17384B"
    )

    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#DCE5EB")
    ax.tick_params(colors="#344D5E")
    ax.grid(axis="x", alpha=0.2)

    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 2,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.1f}%",
            va="center",
            fontweight="bold",
            color="#17384B"
        )

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.caption(
        "This visualization compares survival rates "
        "among first, second and third class passengers."
    )


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.markdown("""
    <div class="hero">
        <div class="hero-icon">📘</div>
        <h1>About the Project</h1>
        <p>Discover the data science and machine learning
        behind the Titanic Survival Simulator.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## Project Details")

    st.markdown("""
    <div class="info-card">
        <h3>🚢 Titanic Survival Interactive Analysis & Simulator</h3>
        <p><b>Domain:</b> Data Science and Machine Learning</p>
        <p><b>Dataset:</b> Kaggle Titanic Dataset</p>
        <p><b>Prediction Model:</b> Logistic Regression</p>
        <p><b>Application:</b> Streamlit</p>
        <p><b>Programming Language:</b> Python</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## Model Performance")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Accuracy", "82.68%")

    with c2:
        st.metric("Precision", "79.69%")

    with c3:
        st.metric("Recall", "73.91%")

    st.metric("F1 Score", "76.69%")
    st.metric("ROC-AUC Score", "87.59%")

    st.markdown("---")

    st.markdown("## Technologies Used")

    st.write(
        "Python | Pandas | NumPy | Scikit-learn | "
        "Matplotlib | Seaborn | Streamlit"
    )

    


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    🚢 TITANIC OCEAN EXPLORER
    <br>
    Interactive Data Science & Machine Learning Project
    <br>
    Educational Project
</div>
""", unsafe_allow_html=True)
