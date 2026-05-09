# SegmentIQ-Customer-Segmentation-Engine


![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat&logo=python)
![Pandas](https://img.shields.io/badge/Pandas-2.0-150458?style=flat&logo=pandas)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-F7931E?style=flat&logo=scikit-learn)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7-11557C?style=flat&logo=matplotlib)
![Streamlit](https://img.shields.io/badge/Streamlit-1.3-FF4B4B?style=flat&logo=streamlit)

RFM-based customer segmentation on 1M+ UK e-commerce transactions using K-Means clustering, PCA visualization, and an interactive Streamlit dashboard.

---

## Problem

Businesses treat all customers the same — same emails, same discounts, same messaging. This project segments 5,878 customers into 4 actionable groups using purchase behavior so marketing efforts can be targeted precisely.

---

## Dataset

Online Retail II — UCI Machine Learning Repository  
1,067,371 transactions | UK e-commerce | 2009-2011  
https://archive.ics.uci.edu/dataset/502/online+retail+ii

---

## Methodology

**Step 1 — Data Cleaning**
- Removed cancelled orders, null customer IDs, negative quantities and prices
- 1,067,371 rows reduced to 805,549 clean transactions

**Step 2 — RFM Feature Engineering**
- Recency: days since last purchase
- Frequency: number of unique orders
- Monetary: total spend
- Log-transformed all three features to handle right skew
- StandardScaler applied before clustering

**Step 3 — K-Means Clustering**
- Tested K=2 to K=9 using elbow method and silhouette score
- K=4 selected — clear elbow bend and strong business interpretability
- Silhouette score: 0.36 at K=4

**Step 4 — PCA Visualization**
- Reduced 3D RFM space to 2D
- PC1 explains 76.4% variance, PC2 explains 18.9%
- Total variance explained: 95.1%

---

## Results

| Segment | Customers | Avg Recency | Avg Frequency | Avg Monetary |
|---|---|---|---|---|
| Champions | 1,188 | 27 days | 19 orders | £11,014 |
| Loyal | 1,465 | 228 days | 5 orders | £2,002 |
| At-Risk | 1,251 | 28 days | 3 orders | £865 |
| Lost | 1,974 | 396 days | 1 order | £326 |

---

## Key Insight

At-Risk customers bought recently (28 days avg) but have very low frequency and spend — they are occasional or new buyers, not churned customers. Standard churn models would miss this nuance entirely.

---

## Business Recommendations

| Segment | Action |
|---|---|
| Champions | Loyalty program, early product access, referral requests |
| Loyal | Upsell higher value products, request referrals |
| At-Risk | Win-back campaigns, discount offers, feedback surveys |
| Lost | Strong reactivation discount or deprioritize |

---
## Run Locally

git clone https://github.com/preethikgha/SegmentIQ-Customer-Segmentation-Engine.git

cd SegmentIQ-Customer-Segmentation-Engine

pip install -r requirements.txt

streamlit run app.py


---
# Author
By Preethikgha M

