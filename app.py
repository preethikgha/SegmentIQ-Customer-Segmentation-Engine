import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Customer Segmentation", layout="wide")

st.title("Customer Segmentation Dashboard")
st.markdown("RFM-based clustering on UK e-commerce data — 5,878 customers segmented into 4 groups")

rfm = pd.read_csv("data/rfm_segmented.csv")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Customers", len(rfm))
col2.metric("Champions", len(rfm[rfm["Segment"] == "Champions"]))
col3.metric("At-Risk", len(rfm[rfm["Segment"] == "At-Risk"]))
col4.metric("Lost", len(rfm[rfm["Segment"] == "Lost"]))

st.markdown("---")

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Segment Distribution")
    counts = rfm["Segment"].value_counts()
    fig, ax = plt.subplots()
    ax.pie(counts, labels=counts.index, autopct="%1.1f%%", colors=["gold", "steelblue", "orange", "tomato"])
    st.pyplot(fig)

with col_right:
    st.subheader("PCA Projection")
    features = rfm[["Recency_log", "Frequency_log", "Monetary_log"]]
    scaled = StandardScaler().fit_transform(features)
    components = PCA(n_components=2).fit_transform(scaled)
    rfm["PC1"] = components[:, 0]
    rfm["PC2"] = components[:, 1]
    colors = {"Champions": "gold", "Loyal": "steelblue", "At-Risk": "orange", "Lost": "tomato"}
    fig, ax = plt.subplots()
    for segment, color in colors.items():
        subset = rfm[rfm["Segment"] == segment]
        ax.scatter(subset["PC1"], subset["PC2"], label=segment, color=color, alpha=0.4, s=10)
    ax.legend()
    st.pyplot(fig)

st.markdown("---")
st.subheader("Segment Profiles")

profile = rfm.groupby("Segment")[["Recency", "Frequency", "Monetary"]].mean().round(2)
st.dataframe(profile, use_container_width=True)

st.markdown("---")
st.subheader("Filter by Segment")

selected = st.selectbox("Choose a segment", rfm["Segment"].unique())
filtered = rfm[rfm["Segment"] == selected][["Customer ID", "Recency", "Frequency", "Monetary"]]
st.dataframe(filtered, use_container_width=True)

recommendations = {
    "Champions": "Reward with loyalty program, ask for reviews, offer early access to new products",
    "Loyal": "Upsell higher value products, request referrals",
    "At-Risk": "Send win-back campaigns, offer discounts, ask for feedback",
    "Lost": "Send reactivation email with strong discount or write off"
}
st.info(recommendations[selected])