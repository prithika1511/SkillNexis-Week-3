
# Assignment 1: K-Means Clustering on Iris Dataset

# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load Iris dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)

# Display dataset information
print("First five rows of Iris Dataset:")
print(X.head())

print("\nDataset Shape:", X.shape)

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply K-Means Clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# Add cluster labels to dataset
X["Cluster"] = clusters

print("\nCluster Assignments:")
print(X.head(10))

print("\nNumber of data points in each cluster:")
print(X["Cluster"].value_counts().sort_index())

# Visualize clusters using scatter plot
plt.figure(figsize=(8, 6))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=clusters,
    cmap="viridis",
    s=50
)

plt.xlabel("Sepal Length (Standardized)")
plt.ylabel("Sepal Width (Standardized)")
plt.title("K-Means Clustering on Iris Dataset (K=3)")
plt.colorbar(label="Cluster")
plt.grid(True)

plt.tight_layout()
plt.savefig("kmeans_clusters.png", dpi=300)
plt.show()
