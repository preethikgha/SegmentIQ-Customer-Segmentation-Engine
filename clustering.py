import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

rfm = pd.read_csv("data/rfm.csv")

features = rfm[["Recency_log", "Frequency_log", "Monetary_log"]]
scaler = StandardScaler()
scaled = scaler.fit_transform(features)

inertia = []
sil_scores = []
k_range = range(2, 10)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(scaled)
    inertia.append(km.inertia_)
    sil_scores.append(silhouette_score(scaled, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(k_range, inertia, marker="o")
axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of Clusters")
axes[0].set_ylabel("Inertia")

axes[1].plot(k_range, sil_scores, marker="o", color="orange")
axes[1].set_title("Silhouette Score")
axes[1].set_xlabel("Number of Clusters")
axes[1].set_ylabel("Score")

plt.tight_layout()
plt.savefig("outputs/elbow_silhouette.png")
print("Saved outputs/elbow_silhouette.png")

best_k = k_range[sil_scores.index(max(sil_scores))]
print("Best K by silhouette:", best_k)

km_final = KMeans(n_clusters=4, random_state=42, n_init=10)
rfm["Cluster"] = km_final.fit_predict(scaled)

cluster_summary = rfm.groupby("Cluster")[["Recency_log", "Frequency_log", "Monetary_log"]].mean()

champions = cluster_summary["Frequency_log"].idxmax()
lost = cluster_summary["Recency_log"].idxmax()
remaining = [c for c in cluster_summary.index if c not in [champions, lost]]
loyal = cluster_summary.loc[remaining, "Monetary_log"].idxmax()
at_risk = [c for c in remaining if c != loyal][0]

segment_map = {champions: "Champions", lost: "Lost", loyal: "Loyal", at_risk: "At-Risk"}
rfm["Segment"] = rfm["Cluster"].map(segment_map)

print(rfm["Segment"].value_counts())
rfm.to_csv("data/rfm_segmented.csv", index=False)
print("Saved to data/rfm_segmented.csv")