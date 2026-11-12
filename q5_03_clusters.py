"""
ANT Fleet Risk - Q5 Step 3: Cluster drivers into behavioural profiles
Why     : Step 2 showed driver attributes do not rank drivers by risk
          (Spearman 0.05). Risk is behavioural, so we group drivers by
          HOW they drive instead.
Method  : Per-driver behaviour features -> standardise -> K-Means.
          Silhouette reported for k=2..6; k=3 used for the business framing.
          Clusters named Safe / Moderate / Aggressive by mean risk factor.
Input   : q5_model_data.csv, riskfactor.tsv
Output  : silhouette scores, cluster profiles, q5_driver_clusters.png,
          q5_driver_clusters.csv (importable into Power BI)
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

df = pd.read_csv("q5_model_data.csv")
rf = pd.read_csv("riskfactor.tsv", sep="\t")

# 1. Abnormal events per driver by type, as rates per million miles
counts = (df[df["abnormal"] == 1]
          .pivot_table(index="driverid", columns="event", values="abnormal",
                       aggfunc="count", fill_value=0)
          .reindex(rf["driverid"], fill_value=0))
miles = rf.set_index("driverid")["totmiles"]
rates = counts.div(miles, axis=0) * 1e6
rates.columns = [c.replace(" ", "_") + "_per_M" for c in rates.columns]

# 2. Speed habits across ALL readings, normal ones included
speed = df.groupby("driverid").agg(
    mean_velocity=("velocity", "mean"),
    pct_over_60=("velocity", lambda v: (v > 60).mean() * 100),
    idle_share=("idling_ind", "mean"))

feat = rates.join(speed)
X = StandardScaler().fit_transform(feat)

# 3. How many natural groups? Higher silhouette = better separated
print("Silhouette by k:")
for k in range(2, 7):
    lab = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(X)
    print(f"  k={k}: {silhouette_score(X, lab):.3f}")

km = KMeans(n_clusters=3, n_init=20, random_state=42).fit(X)
feat["cluster"] = km.labels_
feat = feat.join(rf.set_index("driverid")[["events", "riskfactor"]])

# Name clusters by mean risk factor: lowest = Safe, highest = Aggressive
order = feat.groupby("cluster")["riskfactor"].mean().sort_values().index
feat["profile"] = feat["cluster"].map(dict(zip(order, ["Safe", "Moderate", "Aggressive"])))

print("\nCluster profiles (means):")
print(feat.drop(columns="cluster").groupby("profile").mean(numeric_only=True).round(2).T)
print("\nDrivers per profile:")
for p in ["Safe", "Moderate", "Aggressive"]:
    ids = feat.index[feat["profile"] == p].tolist()
    print(f"  {p} ({len(ids)}): {', '.join(ids)}")

# 4. 2-D view of the clusters (PCA) for slide 7
pca = PCA(n_components=2).fit(X)
xy = pca.transform(X)
colors = {"Safe": "tab:green", "Moderate": "tab:orange", "Aggressive": "tab:red"}
plt.figure(figsize=(8, 6))
for p, c in colors.items():
    m = (feat["profile"] == p).values
    plt.scatter(xy[m, 0], xy[m, 1], c=c, s=80, label=p)
for (px, py), d in zip(xy, feat.index):
    plt.annotate(d, (px, py), fontsize=8, xytext=(4, 4), textcoords="offset points")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} of variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} of variance)")
plt.title("Driver behavioural profiles (K-Means, k=3)")
plt.legend()
plt.tight_layout()
plt.savefig("q5_driver_clusters.png", dpi=150)

feat.reset_index().to_csv("q5_driver_clusters.csv", index=False)
print("\nSaved q5_driver_clusters.png and q5_driver_clusters.csv")