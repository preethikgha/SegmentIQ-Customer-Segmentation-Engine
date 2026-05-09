import pandas as pd
import numpy as np

df = pd.read_csv("data/cleaned.csv", parse_dates=["InvoiceDate"])

snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = df.groupby("Customer ID").agg(
    Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
    Frequency=("Invoice", "nunique"),
    Monetary=("Revenue", "sum")
).reset_index()

print("RFM shape:", rfm.shape)
print(rfm.describe())

rfm["Recency_log"] = np.log1p(rfm["Recency"])
rfm["Frequency_log"] = np.log1p(rfm["Frequency"])
rfm["Monetary_log"] = np.log1p(rfm["Monetary"])

rfm.to_csv("data/rfm.csv", index=False)
print("Saved to data/rfm.csv")