import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import streamlit as st

df = pd.read_csv("Mall_Customers.csv")

features = ["Annual Income (k$)", "Spending Score (1-100)"]
X = df[features].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

inertias = []
K_range = range(2, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

best_k = 5
kmeans = KMeans(n_clusters=best_k, random_state=42)
df["KMeans_Cluster"] = kmeans.fit_predict(X_scaled)

sil_score = silhouette_score(X_scaled, df["KMeans_Cluster"])

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
df["PCA1"] = X_pca[:, 0]
df["PCA2"] = X_pca[:, 1]

dbscan = DBSCAN(eps=0.5, min_samples=5)
df["DBSCAN_Cluster"] = dbscan.fit_predict(X_scaled)

if not os.path.exists("plots"):
    os.makedirs("plots")

plt.figure(figsize=(8, 6))
plt.plot(list(K_range), inertias, marker="o")
plt.title("Elbow Method - KMeans")
plt.xlabel("K")
plt.ylabel("Inertia")
plt.grid(True)
plt.savefig("plots/elbow.png")
plt.close()

plt.figure(figsize=(8, 6))
sns.scatterplot(
    x=df["Annual Income (k$)"],
    y=df["Spending Score (1-100)"],
    hue=df["KMeans_Cluster"],
    palette="tab10"
)
plt.title(f"KMeans Segments (k={best_k})")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend(title="Cluster")
plt.savefig("plots/kmeans_segments.png")
plt.close()

plt.figure(figsize=(8, 6))
sns.scatterplot(
    x=df["PCA1"],
    y=df["PCA2"],
    hue=df["KMeans_Cluster"],
    palette="tab10"
)
plt.title("PCA - KMeans Segments")
plt.xlabel("PCA1")
plt.ylabel("PCA2")
plt.legend(title="Cluster")
plt.savefig("plots/pca_kmeans.png")
plt.close()

plt.figure(figsize=(8, 6))
sns.scatterplot(
    x=df["Annual Income (k$)"],
    y=df["Spending Score (1-100)"],
    hue=df["DBSCAN_Cluster"],
    palette="tab10"
)
plt.title("DBSCAN Segments")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend(title="Cluster")
plt.savefig("plots/dbscan_clusters.png")
plt.close()

plt.figure(figsize=(8, 6))
sns.histplot(df["Annual Income (k$)"], kde=True, bins=20)
plt.title("Annual Income Distribution")
plt.savefig("plots/income_hist.png")
plt.close()

plt.figure(figsize=(8, 6))
sns.histplot(df["Spending Score (1-100)"], kde=True, bins=20)
plt.title("Spending Score Distribution")
plt.savefig("plots/spending_hist.png")
plt.close()

def run_dashboard():
    st.title("Customer Segmentation Dashboard")

    selected_cluster = st.selectbox("Cluster seç", df["KMeans_Cluster"].unique())
    st.subheader("Seçilen Cluster Verileri")
    st.dataframe(df[df["KMeans_Cluster"] == selected_cluster])

    st.subheader("Data Preview")
    st.dataframe(df.head())

    st.subheader("KMeans Cluster Summary")
    st.write(df.groupby("KMeans_Cluster")[features].mean())

    st.subheader("Silhouette Score")
    st.write(f"Silhouette Score (KMeans, k={best_k}): {sil_score:.3f}")

    st.subheader("Elbow Method")
    st.image("plots/elbow.png")

    st.subheader("KMeans Segments (Feature Space)")
    st.image("plots/kmeans_segments.png")

    st.subheader("PCA - KMeans Segments")
    st.image("plots/pca_kmeans.png")

    st.subheader("DBSCAN Segments")
    st.image("plots/dbscan_clusters.png")

    st.subheader("Distributions")
    col1, col2 = st.columns(2)
    with col1:
        st.image("plots/income_hist.png")
    with col2:
        st.image("plots/spending_hist.png")

if __name__ == "__main__":
    run_dashboard()

