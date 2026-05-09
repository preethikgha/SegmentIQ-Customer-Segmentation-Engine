import pandas as pd
import matplotlib.pyplot as plt

rfm = pd.read_csv("data/rfm_segmented.csv")

profile = rfm.groupby("Segment")[["Recency", "Frequency", "Monetary"]].mean().round(2)
print(profile)

profile.to_csv("outputs/segment_profile.csv")
print("Saved outputs/segment_profile.csv")

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
metrics = ["Recency", "Frequency", "Monetary"]
colors = ["tomato", "steelblue", "gold"]

for i, metric in enumerate(metrics):
    axes[i].bar(profile.index, profile[metric], color=colors[i])
    axes[i].set_title(f"Avg {metric} by Segment")
    axes[i].set_xlabel("Segment")
    axes[i].set_ylabel(metric)
    axes[i].tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.savefig("outputs/segment_profiles.png", dpi=150)
print("Saved outputs/segment_profiles.png")

recommendations = {
    "Champions": "Reward with loyalty program, ask for reviews, early access to new products",
    "Loyal": "Upsell higher value products, request referrals",
    "At-Risk": "Send win-back campaigns, offer discounts, ask for feedback",
    "Lost": "Send reactivation email with strong discount or write off"
}

print("\nBusiness Recommendations:")
for segment, rec in recommendations.items():
    print(f"{segment}: {rec}")