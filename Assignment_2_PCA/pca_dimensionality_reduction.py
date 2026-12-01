
# Assignment 2: PCA on Iris Dataset

# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load Iris dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)

# Display original dataset
print("Original Iris Dataset:")
print(X.head())

print("\nOriginal Dataset Shape:", X.shape)

# Standardize the dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA to reduce dimensions to 2
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Create a new DataFrame with principal components
pca_df = pd.DataFrame(
    X_pca,
    columns=["Principal Component 1", "Principal Component 2"]
)

print("\nReduced Dataset:")
print(pca_df.head())

print("\nReduced Dataset Shape:", pca_df.shape)

# Display explained variance
print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

print(
    "\nTotal Variance Retained:",
    round(sum(pca.explained_variance_ratio_) * 100, 2),
    "%"
)

# Visualize PCA results
plt.figure(figsize=(8, 6))

plt.scatter(
    pca_df["Principal Component 1"],
    pca_df["Principal Component 2"],
    c=iris.target,
    cmap="viridis",
    s=50
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA on Iris Dataset (4D to 2D)")
plt.colorbar(label="Actual Iris Species")
plt.grid(True)

plt.tight_layout()
plt.savefig("pca_visualization.png", dpi=300)
plt.show()
