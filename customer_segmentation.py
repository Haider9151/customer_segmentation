"""Customer Segmentation with K-Means (Mall Customers dataset).

Dataset: https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python
Save it as Mall_Customers.csv next to this script.
Run: pip install pandas numpy scikit-learn matplotlib seaborn
     python customer_segmentation.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

os.makedirs("outputs", exist_ok=True)

# ---------- 1. Load & clean ----------
df = pd.read_csv("Mall_Customers.csv")
df = df.rename(columns={"Annual Income (k$)": "Income", "Spending Score (1-100)": "Spending"})
df = df.drop_duplicates().dropna()
print(df.describe().round(1))

# ---------- 2. Scale features ----------
features = ["Age", "Income", "Spending"]
X = StandardScaler().fit_transform(df[features])

# ---------- 3. Elbow method + silhouette ----------
ks = range(2, 11)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ks, inertia, "o-"); ax[0].set(title="Elbow Method", xlabel="k", ylabel="Inertia")
ax[1].plot(ks, sil, "o-", c="green"); ax[1].set(title="Silhouette Score", xlabel="k")
plt.tight_layout(); plt.savefig("outputs/elbow.png", dpi=150); plt.close()

K = 5  # elbow typically bends at 5 for this dataset; confirm on your elbow.png
print("Silhouette scores:", dict(zip(ks, np.round(sil, 3))))

# ---------- 4. Final K-Means ----------
km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
df["Cluster"] = km.labels_

# ---------- 5. Visualize ----------
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="Income", y="Spending", hue="Cluster", palette="tab10", s=60)
centers = StandardScaler().fit(df[features]).inverse_transform(km.cluster_centers_)
plt.scatter(centers[:, 1], centers[:, 2], c="black", marker="X", s=200, label="Centroids")
plt.title("Customer Segments"); plt.legend(); plt.tight_layout()
plt.savefig("outputs/clusters.png", dpi=150); plt.close()

# ---------- 6. Profile clusters ----------
profile = df.groupby("Cluster").agg(
    Customers=("Age", "size"), Age=("Age", "mean"),
    Income=("Income", "mean"), Spending=("Spending", "mean")).round(1)
profile["Share_%"] = (profile["Customers"] / len(df) * 100).round(1)
print(profile)

# ---------- 7. Name segments & marketing actions (rule-based) ----------
inc_mid, spd_mid, age_mid = df["Income"].median(), df["Spending"].median(), df["Age"].median()

def describe(r):
    hi_inc, hi_spd, young = r.Income >= inc_mid, r.Spending >= spd_mid, r.Age < age_mid
    if abs(r.Income - inc_mid) < 0.5 * df["Income"].std() and abs(r.Spending - spd_mid) < 0.5 * df["Spending"].std():
        return "Average Shoppers", "Seasonal promotions, cross-sell bundles, nudges to move them toward higher spend."
    if hi_inc and hi_spd:
        return "Premium Spenders", "VIP/loyalty program, early access to new arrivals, premium bundles."
    if hi_inc and not hi_spd:
        return "Cautious Affluent", "Targeted high-value offers, quality-focused messaging, personalised outreach to raise engagement."
    if not hi_inc and hi_spd:
        return ("Trend-Driven Youth" if young else "Value Enthusiasts",
                "Flash sales, installment/BNPL options, social media and influencer campaigns." if young
                else "Discount coupons, reward points, bundle deals.")
    return ("Budget Conscious" if young else "Budget Seniors",
            "Low-cost entry offers, clearance promotions, referral rewards." if young
            else "Essentials discounts, in-store assistance, simple loyalty perks.")

names, actions = zip(*[describe(r) for r in profile.itertuples()])
profile["Segment"], profile["Action"] = names, actions
df["Segment"] = df["Cluster"].map(profile["Segment"])

# ---------- 8. Save labels + per-segment report ----------
df.to_csv("outputs/customers_with_clusters.csv", index=False)
profile.to_csv("outputs/cluster_profile.csv")

with open("outputs/segment_report.md", "w", encoding="utf-8") as f:
    f.write(f"# Customer Segmentation Report\n\nTotal customers: {len(df)} | Clusters (k): {K}\n\n")
    for c, r in profile.iterrows():
        f.write(f"## Cluster {c}: {r.Segment}\n"
                f"- **Size:** {int(r.Customers)} customers ({r['Share_%']}%)\n"
                f"- **Avg age:** {r.Age} | **Avg income:** ${r.Income}k | **Avg spending score:** {r.Spending}\n"
                f"- **Marketing action:** {r.Action}\n\n")
print("Saved: outputs/ (elbow.png, clusters.png, customers_with_clusters.csv, cluster_profile.csv, segment_report.md)")
