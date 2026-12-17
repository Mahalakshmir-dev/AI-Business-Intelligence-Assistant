
import streamlit as st
import pandas as pd
import plotly.express as px

from bi_engine import BusinessIntelligenceAssistant


# Page Configuration
st.set_page_config(
    page_title="AI Business Intelligence Assistant",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI Business Intelligence Assistant")
st.write("Analyze business data and generate intelligent insights.")


# Sample Business Dataset
def create_sample_data():
    return pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=30, freq="D"),
        "customer_id": [f"C{i % 10 + 1}" for i in range(30)],
        "category": ["Electronics", "Clothing", "Food"] * 10,
        "revenue": [
            1200, 850, 600, 1500, 900,
            700, 1800, 950, 650, 1300,
            1100, 800, 750, 1600, 1000,
            900, 2000, 850, 700, 1400,
            1250, 950, 800, 1700, 1100,
            1000, 2200, 900, 750, 1550
        ],
        "quantity": [2, 3, 1, 4, 2, 2, 5, 3, 1, 4] * 3
    })


# Sidebar Data Settings
st.sidebar.header("⚙️ Data Settings")

uploaded_file = st.sidebar.file_uploader(
    "Upload Business CSV File",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)
        st.sidebar.success("CSV uploaded successfully!")
    except Exception as error:
        st.error(f"Unable to read CSV: {error}")
        st.stop()
else:
    data = create_sample_data()
    st.sidebar.info("Using sample business data.")


# Dataset Validation
if "revenue" not in data.columns:
    st.error("Your CSV must contain a 'revenue' column.")
    st.stop()


# Initialize BI Assistant
assistant = BusinessIntelligenceAssistant(data)
data = assistant.load_data()


# Navigation
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Data Analysis",
        "Trend Analysis",
        "Anomaly Detection",
        "Predictive Analytics",
        "Customer Segmentation",
        "AI Recommendations",
        "Business Report",
        "NLP Sentiment Analysis"
    ]
)


# 1. Dashboard
if page == "Dashboard":

    st.header("Business Performance Dashboard")

    kpis = assistant.get_kpis()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "💰 Total Revenue",
        f"₹{kpis['Total Revenue']:,.2f}"
    )

    col2.metric(
        "📦 Total Records",
        kpis["Total Records"]
    )

    col3.metric(
        "📈 Average Revenue",
        f"₹{kpis['Average Revenue']:,.2f}"
    )

    st.subheader("Revenue Overview")

    trend = assistant.get_trends()

    if not trend.empty:

        fig = px.line(
            trend,
            x="month",
            y="revenue",
            markers=True,
            title="Monthly Revenue Trend"
        )

        st.plotly_chart(fig, use_container_width=True)

    if "category" in data.columns:

        category_data = (
            data.groupby("category")["revenue"]
            .sum()
            .reset_index()
        )

        fig = px.bar(
            category_data,
            x="category",
            y="revenue",
            color="category",
            title="Revenue by Category"
        )

        st.plotly_chart(fig, use_container_width=True)


# 2. Data Analysis
elif page == "Data Analysis":

    st.header("📋 Business Data Analysis")

    st.subheader("Dataset Preview")

    st.dataframe(data, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Dataset Information")
        st.write("Rows:", data.shape[0])
        st.write("Columns:", data.shape[1])

    with col2:

        st.subheader("Missing Values")

        missing_data = (
            data.isnull()
            .sum()
            .reset_index()
            .rename(columns={
                "index": "Column",
                0: "Missing Values"
            })
        )

        st.dataframe(
            missing_data,
            use_container_width=True
        )


# 3. Trend Analysis
elif page == "Trend Analysis":

    st.header("📈 Trend Analysis")

    trends = assistant.get_trends()

    if not trends.empty:

        fig = px.line(
            trends,
            x="month",
            y="revenue",
            markers=True,
            title="Revenue Trends"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            trends,
            use_container_width=True
        )

    else:
        st.warning("Date and revenue columns are required.")


# 4. Anomaly Detection
elif page == "Anomaly Detection":

    st.header("🚨 Anomaly Detection")

    anomalies = assistant.detect_anomalies()

    if anomalies.empty:

        st.success("No unusual revenue records detected.")

    else:

        st.warning(
            f"{len(anomalies)} unusual records detected."
        )

        st.dataframe(
            anomalies,
            use_container_width=True
        )


# 5. Predictive Analytics
elif page == "Predictive Analytics":

    st.header("🤖 Predictive Analytics")

    predictions = assistant.predict_revenue()

    if predictions is not None:

        st.dataframe(
            predictions,
            use_container_width=True
        )

        fig = px.scatter(
            predictions,
            x="Actual Revenue",
            y="Predicted Revenue",
            title="Actual vs Predicted Revenue"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.warning(
            "Prediction requires at least 2 valid revenue records."
        )


# 6. Customer Segmentation
elif page == "Customer Segmentation":

    st.header("👥 Customer Segmentation")

    segments = assistant.segment_customers()

    if not segments.empty:

        st.dataframe(
            segments,
            use_container_width=True
        )

        st.bar_chart(
            segments["customer_segment"].value_counts()
        )

    else:

        st.warning(
            "Customer ID and revenue columns are required, "
            "with at least 3 customers."
        )


# 7. AI Recommendations
elif page == "AI Recommendations":

    st.header("💡 Intelligent Business Recommendations")

    recommendations = assistant.generate_recommendations()

    for number, recommendation in enumerate(
        recommendations, start=1
    ):

        st.info(
            f"{number}. {recommendation}"
        )


# 8. Business Report
elif page == "Business Report":

    st.header("📄 Automated Business Report")

    report = assistant.generate_report()

    st.text(report)

    st.download_button(
        label="⬇️ Download Business Report",
        data=report,
        file_name="business_intelligence_report.txt",
        mime="text/plain"
    )


# 9. NLP Sentiment Analysis
elif page == "NLP Sentiment Analysis":

    st.header("🧠 NLP - Customer Sentiment Analysis")

    st.write(
        "Analyze customer reviews and identify their sentiment."
    )

    review = st.text_area(
        "Enter Customer Review",
        placeholder=(
            "Example: The product is excellent "
            "and delivery is very fast."
        ),
        height=120
    )

    if st.button("🔍 Analyze Sentiment"):

        if review.strip():

            result = assistant.analyze_sentiment(review)

            sentiment = result["sentiment"]

            st.subheader("Sentiment Analysis Result")

            if sentiment == "Positive":

                st.success("😊 Positive Sentiment")

            elif sentiment == "Negative":

                st.error("😞 Negative Sentiment")

            else:

                st.info("😐 Neutral Sentiment")

            col1, col2 = st.columns(2)

            col1.metric(
                "Positive Words",
                result["positive_words"]
            )

            col2.metric(
                "Negative Words",
                result["negative_words"]
            )

            st.write("Customer Review:")
            st.write(review)

        else:

            st.warning("Please enter a customer review.")


# Sidebar Footer
st.sidebar.markdown("---")

st.sidebar.caption(
    "AI Business Intelligence Assistant | Python & Streamlit"
)
