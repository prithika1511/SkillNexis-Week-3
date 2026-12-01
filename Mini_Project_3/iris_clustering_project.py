
# Mini Project 3: Iris Flower Clustering Project
# Dataset: Kaggle Iris Species Dataset

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

# Step 1: Load the Kaggle Dataset
project_dir = Path(__file__).resolve().parent
dataset_path = project_dir / "dataset" / "Iris.csv"

df = pd.read_csv(dataset_path)

print("IRIS FLOWER CLUSTERING PROJECT")
print("=" * 45)

print("\nFirst Five Rows of Dataset:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nDataset Shape:", df.shape)

# Step 2: Separate Features and Actual Labels
# Identify the species column
species_column = next(
    col for col in df.columns
    if col.strip().lower() == "species"
)

# Select numerical features and exclude the ID column
feature_columns = [
    col for col in df.select_dtypes(include=np.number).columns
    if col.strip().lower() != "id"
]

X = df[feature_columns]
y = df[species_column]

print("\nSelected Features:")
print(feature_columns)

print("\nActual Iris Species:")
print(y.value_counts())

# Step 3: Standardize the Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 4: Apply K-Means Clustering
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

predicted_clusters = kmeans.fit_predict(X_scaled)

print("\nK-Means Clustering Completed Successfully!")

# Display predicted cluster distribution
print("\nPredicted Cluster Distribution:")
print(pd.Series(predicted_clusters).value_counts().sort_index())

# Step 5: Compare Predicted Clusters with Actual Species
comparison = pd.DataFrame({
    "Actual Species": y.values,
    "Predicted Cluster": predicted_clusters
})

print("\nActual Species vs Predicted Clusters:")
print(comparison.head(15))

comparison_table = pd.crosstab(
    comparison["Actual Species"],
    comparison["Predicted Cluster"]
)

print("\nCluster Comparison Table:")
print(comparison_table)

# Save comparison table
comparison_table.to_csv(
    project_dir / "cluster_comparison.csv"
)

# Step 6: Evaluate Clustering Performance
ari = adjusted_rand_score(y, predicted_clusters)
silhouette = silhouette_score(X_scaled, predicted_clusters)

print("\nCLUSTERING EVALUATION")
print("=" * 35)
print("Adjusted Rand Index:", round(ari, 4))
print("Silhouette Score:", round(silhouette, 4))

# Step 7: Apply PCA for 2D Visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

variance = sum(pca.explained_variance_ratio_) * 100

print("\nPCA Reduced Dataset Shape:", X_pca.shape)
print("Total Variance Retained:", round(variance, 2), "%")

# Step 8: Visualize Predicted Clusters and Actual Species
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Predicted clusters
scatter1 = axes[0].scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=predicted_clusters,
    cmap="viridis",
    s=50
)

axes[0].set_title("K-Means Predicted Clusters")
axes[0].set_xlabel("Principal Component 1")
axes[0].set_ylabel("Principal Component 2")
axes[0].grid(True)

fig.colorbar(
    scatter1,
    ax=axes[0],
    label="Predicted Cluster"
)

# Actual species
species_names = sorted(y.unique())
species_codes = pd.Categorical(
    y,
    categories=species_names
).codes

scatter2 = axes[1].scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=species_codes,
    cmap="viridis",
    s=50
)

axes[1].set_title("Actual Iris Species")
axes[1].set_xlabel("Principal Component 1")
axes[1].set_ylabel("Principal Component 2")
axes[1].grid(True)

colorbar = fig.colorbar(
    scatter2,
    ax=axes[1],
    ticks=range(len(species_names))
)

colorbar.ax.set_yticklabels(species_names)
colorbar.set_label("Actual Species")

plt.tight_layout()

plt.savefig(
    project_dir / "iris_cluster_comparison.png",
    dpi=300
)

plt.show()

# Step 9: Visualize Cluster Comparison Table
plt.figure(figsize=(8, 5))

plt.imshow(
    comparison_table.values,
    cmap="Blues",
    aspect="auto"
)

plt.colorbar(label="Number of Flowers")

plt.xticks(
    range(len(comparison_table.columns)),
    comparison_table.columns
)

plt.yticks(
    range(len(comparison_table.index)),
    comparison_table.index
)

plt.xlabel("Predicted Cluster")
plt.ylabel("Actual Species")
plt.title("Actual Species vs Predicted Clusters")

for i in range(comparison_table.shape[0]):
    for j in range(comparison_table.shape[1]):
        plt.text(
            j,
            i,
            comparison_table.iloc[i, j],
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    project_dir / "cluster_comparison_visualization.png",
    dpi=300
)

plt.show()

print("\nMini Project 3 Completed Successfully!")
print("All graphs and comparison files saved successfully.")
