
import pandas as pd
import numpy as np


class BusinessIntelligenceAssistant:

    def __init__(self, data):
        self.data = data.copy()

    def load_data(self):
        self.data.columns = (
            self.data.columns.str.strip().str.lower()
        )

        if "date" in self.data.columns:
            self.data["date"] = pd.to_datetime(
                self.data["date"], errors="coerce"
            )

        if "revenue" in self.data.columns:
            self.data["revenue"] = pd.to_numeric(
                self.data["revenue"], errors="coerce"
            )

        return self.data

    # 1. KPI Monitoring
    def get_kpis(self):
        if "revenue" not in self.data.columns:
            return {
                "Total Revenue": 0,
                "Total Records": len(self.data),
                "Average Revenue": 0
            }

        revenue = self.data["revenue"].dropna()

        return {
            "Total Revenue": round(float(revenue.sum()), 2),
            "Total Records": len(self.data),
            "Average Revenue": round(float(revenue.mean()), 2)
            if not revenue.empty else 0
        }

    # 2. Trend Analysis
    def get_trends(self):
        df = self.data.copy()

        if "date" not in df.columns or "revenue" not in df.columns:
            return pd.DataFrame()

        df = df.dropna(subset=["date", "revenue"])

        if df.empty:
            return pd.DataFrame()

        df["month"] = df["date"].dt.to_period("M").astype(str)

        return (
            df.groupby("month")["revenue"]
            .sum()
            .reset_index()
        )

    # 3. Anomaly Detection
    def detect_anomalies(self):
        df = self.data.copy()

        if "revenue" not in df.columns:
            return pd.DataFrame()

        df = df.dropna(subset=["revenue"])

        if len(df) < 5:
            return pd.DataFrame()

        mean = df["revenue"].mean()
        std = df["revenue"].std()

        if pd.isna(std) or std == 0:
            return pd.DataFrame()

        df["z_score"] = (df["revenue"] - mean) / std

        return df[df["z_score"].abs() > 2]

    # 4. Predictive Analytics
    def predict_revenue(self):
        df = self.data.copy()

        if "revenue" not in df.columns:
            return None

        df = df.dropna(subset=["revenue"])

        if len(df) < 2:
            return None

        x = np.arange(len(df))
        y = df["revenue"].values

        coefficients = np.polyfit(x, y, 1)
        predictions = np.polyval(coefficients, x)

        return pd.DataFrame({
            "Actual Revenue": y,
            "Predicted Revenue": predictions
        })

    # 5. Customer Segmentation
    def segment_customers(self):
        df = self.data.copy()

        if "customer_id" not in df.columns:
            return pd.DataFrame()

        if "revenue" not in df.columns:
            return pd.DataFrame()

        customer_data = (
            df.groupby("customer_id")["revenue"]
            .mean()
            .reset_index()
        )

        if len(customer_data) < 3:
            return pd.DataFrame()

        customer_data["customer_segment"] = pd.qcut(
            customer_data["revenue"].rank(method="first"),
            q=3,
            labels=["Low", "Medium", "High"]
        )

        return customer_data

    # 6. Intelligent Recommendations
    def generate_recommendations(self):
        recommendations = []

        kpis = self.get_kpis()

        if kpis["Total Revenue"] > 0:
            recommendations.append(
                "Business revenue is positive. Continue monitoring sales performance."
            )
        else:
            recommendations.append(
                "Review sales activities and identify revenue improvement opportunities."
            )

        anomalies = self.detect_anomalies()

        if not anomalies.empty:
            recommendations.append(
                "Unusual revenue records detected. Investigate these transactions."
            )
        else:
            recommendations.append(
                "No significant revenue anomalies detected using the current statistical rule."
            )

        if "category" in self.data.columns:
            recommendations.append(
                "Compare product categories to identify high-performing areas."
            )

        if "customer_id" in self.data.columns:
            recommendations.append(
                "Use customer segments to plan targeted marketing strategies."
            )

        recommendations.append(
            "Review KPIs and revenue trends regularly for better business decisions."
        )

        return recommendations

    # 7. NLP - Sentiment Analysis
    def analyze_sentiment(self, text):

        positive_words = [
            "good", "great", "excellent", "happy",
            "amazing", "fast", "love", "best",
            "satisfied", "wonderful"
        ]

        negative_words = [
            "bad", "poor", "worst", "slow",
            "hate", "disappointed", "problem",
            "terrible", "unsatisfied", "defective"
        ]

        words = str(text).lower().split()

        positive_count = sum(
            word.strip(".,!?") in positive_words
            for word in words
        )

        negative_count = sum(
            word.strip(".,!?") in negative_words
            for word in words
        )

        if positive_count > negative_count:
            sentiment = "Positive"
        elif negative_count > positive_count:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"

        return {
            "sentiment": sentiment,
            "positive_words": positive_count,
            "negative_words": negative_count
        }

    # 8. Automated Business Report
    def generate_report(self):
        report = [
            "AI BUSINESS INTELLIGENCE REPORT",
            "=" * 40,
            ""
        ]

        report.append("KEY PERFORMANCE INDICATORS")

        for name, value in self.get_kpis().items():
            report.append(f"{name}: {value}")

        report.append("")
        report.append("BUSINESS RECOMMENDATIONS")

        for number, item in enumerate(
            self.generate_recommendations(), start=1
        ):
            report.append(f"{number}. {item}")

        report.append("")
        report.append("Report generated successfully.")

        return "\n".join(report)
