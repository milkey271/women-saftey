import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pydeck as pdk
import re

from collections import Counter
from transformers import pipeline
from wordcloud import WordCloud

# =========================
# CONFIG
# =========================
st.set_page_config(page_title="Women Safety Dashboard", layout="wide")

# =========================
# MODEL
# =========================
@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis")

classifier = load_model()

# =========================
# SESSION STATE
# =========================
if "data" not in st.session_state:
    st.session_state.data = None

# =========================
# FILTERS
# =========================
def apply_filters(data):
    st.sidebar.subheader("🔍 Filters")

    filtered = data.copy()

    if "city" in data.columns:
        cities = st.sidebar.multiselect("Select City", data["city"].unique())
        if cities:
            filtered = filtered[filtered["city"].isin(cities)]

    sentiments = st.sidebar.multiselect(
        "Select Sentiment", ["positive", "negative", "neutral"]
    )
    if sentiments:
        filtered = filtered[filtered["sentiment"].isin(sentiments)]

    return filtered

# =========================
# TITLE
# =========================
st.title("🚨 Women Safety Tweet Analysis (India)")

# =========================
# SIDEBAR MENU
# =========================
option = st.sidebar.selectbox(
    "Choose Option",
    [
        "Upload Dataset",
        "Tweet Analyzer",
        "Dashboard",
        "KPI Dashboard",
        "Edit Dataset",
        "Map Heatmap"
    ]
)


# =========================
# 1. UPLOAD DATASET
# =========================
if option == "Upload Dataset":
    st.header("📂 Upload Dataset")

    file = st.file_uploader("Upload CSV file", type=["csv"])

    if file is not None:
        data = pd.read_csv(file)

        # Auto sentiment generation
        if "sentiment" not in data.columns and "tweet" in data.columns:
            st.info("Generating sentiment using AI model...")
            data["sentiment"] = data["tweet"].apply(
                lambda x: classifier(str(x))[0]["label"].lower()
            )

        st.session_state.data = data

        st.success("Dataset uploaded successfully!")
        st.write(data.head())

# =========================
# 2. TWEET ANALYZER
# =========================
elif option == "Tweet Analyzer":
    st.header("🧠 Tweet Analyzer")

    user_input = st.text_area("Enter tweet")

    if st.button("Analyze"):
        if user_input.strip() == "":
            st.warning("Enter a tweet first")
        else:
            result = classifier(user_input)[0]

            label = result["label"]
            score = result["score"]

            if label == "POSITIVE":
                st.success(f"Positive 😊 ({score:.2f})")
            elif label == "NEGATIVE":
                st.error(f"Negative ⚠️ ({score:.2f})")
            else:
                st.info("Neutral")

# =========================
# 3. DASHBOARD (FULL ANALYTICS)
# =========================
elif option == "Dashboard":
    st.header("📊 Analytics Dashboard")

    if st.session_state.data is not None:
        data = apply_filters(st.session_state.data)

        total = len(data)
        counts = data["sentiment"].value_counts()

        pos = counts.get("positive", 0)
        neg = counts.get("negative", 0)
        neu = counts.get("neutral", 0)

        # KPIs mini section
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Tweets", total)
        col2.metric("Positive %", f"{(pos/total)*100:.2f}" if total else "0")
        col3.metric("Negative %", f"{(neg/total)*100:.2f}" if total else "0")
        col4.metric("Neutral %", f"{(neu/total)*100:.2f}" if total else "0")

        st.divider()

        # Bar chart
        st.subheader("Sentiment Distribution")
        fig, ax = plt.subplots()
        counts.plot(kind="bar", ax=ax)
        st.pyplot(fig)

        # City analysis
        if "city" in data.columns:
            st.subheader("City-wise Sentiment %")
            city_sentiment = pd.crosstab(data["city"], data["sentiment"])
            city_percent = city_sentiment.div(city_sentiment.sum(axis=1), axis=0) * 100
            st.write(city_percent)

        # Trend
        if "date" in data.columns:
            st.subheader("📈 Sentiment Trend")
            data["date"] = pd.to_datetime(data["date"])
            trend = data.groupby(["date", "sentiment"]).size().unstack().fillna(0)
            st.line_chart(trend)

        # WordCloud
        st.subheader("☁️ Word Cloud")
        text = " ".join(data["tweet"].astype(str))
        wc = WordCloud(width=800, height=400, background_color='black').generate(text)

        fig, ax = plt.subplots()
        ax.imshow(wc, interpolation='bilinear')
        ax.axis("off")
        st.pyplot(fig)

        # Keywords
        st.subheader("🔍 Top Negative Keywords")
        negative_tweets = data[data["sentiment"] == "negative"]["tweet"]

        words = []
        for tweet in negative_tweets:
            words += re.findall(r'\w+', str(tweet).lower())

        st.write(Counter(words).most_common(10))

        # Download
        csv = data.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download Dataset", csv, "data.csv", "text/csv")

    else:
        st.error("Please upload dataset first")

# =========================
# 4. KPI DASHBOARD (SEPARATE SECTION)
# =========================
elif option == "KPI Dashboard":
    st.header("📊 KPI Dashboard (Safety Metrics)")

    if st.session_state.data is not None:
        data = st.session_state.data

        total = len(data)
        counts = data["sentiment"].value_counts()

        pos = counts.get("positive", 0)
        neg = counts.get("negative", 0)
        neu = counts.get("neutral", 0)

        # Main KPIs
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Tweets", total)
        col2.metric("Positive %", f"{(pos/total)*100:.2f}" if total else "0")
        col3.metric("Negative %", f"{(neg/total)*100:.2f}" if total else "0")
        col4.metric("Neutral %", f"{(neu/total)*100:.2f}" if total else "0")

        st.divider()

        # Safety Index
        st.subheader("🚨 City Safety Index")

        if "city" in data.columns:
            safety = data.groupby("city")["sentiment"].apply(
                lambda x: (x == "negative").sum() / len(x) * 100
            )

            st.bar_chart(safety.sort_values(ascending=False))

        # Risk Level Indicator
        risk_score = (neg / total) * 100 if total else 0

        st.subheader("⚠️ Overall Risk Level")

        if risk_score < 30:
            st.success(f"Low Risk ({risk_score:.2f}%)")
        elif risk_score < 60:
            st.warning(f"Medium Risk ({risk_score:.2f}%)")
        else:
            st.error(f"High Risk ({risk_score:.2f}%)")

    else:
        st.error("Upload dataset first")

# =========================
# 5. EDIT DATASET
# =========================
elif option == "Edit Dataset":
    st.header("✏️ Edit Dataset")

    if st.session_state.data is not None:
        data = st.session_state.data
        st.write(data)

        st.subheader("Add Tweet")
        tweet = st.text_area("Tweet")
        sentiment = st.selectbox("Sentiment", ["positive", "negative", "neutral"])
        city = st.text_input("City")

        if st.button("Add"):
            new_row = {"tweet": tweet, "sentiment": sentiment, "city": city}

            st.session_state.data = pd.concat(
                [data, pd.DataFrame([new_row])],
                ignore_index=True
            )

            st.success("Added successfully")

        st.subheader("Delete Row")
        idx = st.number_input("Index", 0, len(data)-1, 0)

        if st.button("Delete"):
            st.session_state.data = data.drop(idx).reset_index(drop=True)
            st.success("Deleted")

    else:
        st.error("Upload dataset first")

# =========================
# 6. HEATMAP
# =========================
elif option == "Map Heatmap":
    st.header("🗺️ Safety Heatmap")

    if st.session_state.data is not None:
        data = st.session_state.data

        city_coords = {
            "Delhi": [28.6139, 77.2090],
            "Mumbai": [19.0760, 72.8777],
            "Bangalore": [12.9716, 77.5946],
            "Hyderabad": [17.3850, 78.4867],
            "Chennai": [13.0827, 80.2707],
            "Kolkata": [22.5726, 88.3639],
            "Pune": [18.5204, 73.8567],
            "Ahmedabad": [23.0225, 72.5714]
        }

        def weight(s):
            return 1 if s == "negative" else 0.5 if s == "neutral" else 0.2

        heat = []

        for _, row in data.iterrows():
            city = str(row["city"]).strip()
            if city in city_coords:
                lat, lon = city_coords[city]
                heat.append({"lat": lat, "lon": lon, "weight": weight(row["sentiment"])})

        if heat:
            df = pd.DataFrame(heat)

            layer = pdk.Layer(
                "HeatmapLayer",
                data=df,
                get_position='[lon, lat]',
                get_weight="weight",
                radiusPixels=100
            )

            view = pdk.ViewState(latitude=22.59, longitude=78.96, zoom=4)

            st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view))

    else:
        st.error("Upload dataset first")