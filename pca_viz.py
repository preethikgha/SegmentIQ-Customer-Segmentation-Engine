import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

rfm = pd.read_csv("data/rfm_segmented.csv")

features = rfm[["Recency_log", "Frequency_log", "Monetary_log"]]
scaler = StandardScaler()
scaled = scaler.fit_transform(features)

pca = PCA(n_components=2)
components = pca.fit_transform(scaled)

rfm["PC1"] = components[:, 0]
rfm["PC2"] = components[:, 1]

print("Variance explained:", pca.explained_variance_ratio_)
print("Total variance explained:", pca.explained_variance_ratio_.sum())

colors = {"Champions": "gold", "Loyal": "steelblue", "At-Risk": "orange", "Lost": "tomato"}

plt.figure(figsize=(10, 6))
for segment, color in colors.items():
    subset = rfm[rfm["Segment"] == segment]
    plt.scatter(subset["PC1"], subset["PC2"], label=segment, color=color, alpha=0.5, s=20)

plt.title("Customer Segments — PCA Projection")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/pca_clusters.png", dpi=150)
print("Saved outputs/pca_clusters.png")