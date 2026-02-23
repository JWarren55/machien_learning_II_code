from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import numpy as np
import pandas as pd
import matplotlib.pylab as plt

## get data

X, y = fetch_openml(data_id=43560, as_frame=True, return_X_y=True, target_column="Level")

## og data
print(X.dtypes)
print(X.head())

print("-----------------------------------------")

## Drop name
X = X.drop(columns=["Name"])

## Convert numeric-string columns to numeric
for col in ["Attack_Points", "Defense_Points"]:
    X[col] = pd.to_numeric(X[col], errors="coerce")

## encode categorical columns
X = pd.get_dummies(X, columns=["Attributes", "Sub-Types"])

## Convert booleans to numbers True = 1
X = X.astype(float)

## Fill NaNs using column means
X = X.fillna(X.mean())

## Print good data
print(X.dtypes)
print(X.head())

###################################################################### PCA

print("PCA")

## Scale before PCA
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("original shape", X_scaled.shape)

## Fit full PCA to get cumulative explained variance
pca_full = PCA()
pca_full.fit(X_scaled)

cumulative = np.cumsum(pca_full.explained_variance_ratio_)

k90 = np.searchsorted(cumulative, 0.90) + 1
print("PCA for 90%:", k90)

## Fit PCA with chosen number of components
pca = PCA(n_components=k90)
X_pca = pca.fit_transform(X_scaled)
print("Trimmed PCA data shape:", X_pca.shape)

## KMeans on PCA data
kmeans_pca = KMeans(n_clusters=10, n_init="auto", random_state=0)
kmeans_pca.fit(X_pca)

print("Inertia after PCA + KMeans:", kmeans_pca.inertia_)

## Plot cumulative explained variance
plt.figure(figsize=(8, 5))
plt.plot(np.arange(1, len(cumulative) + 1), cumulative)
plt.axhline(0.90, linestyle="--")
plt.axvline(k90, linestyle="--")
plt.xlabel("Number of principal components")
plt.ylabel("Cumulative explained variance")
plt.title("PCA cumulative explained variance (OpenML 43560)")
plt.tight_layout()


######################################################################
# Feature importance via PCA loadings (PC1 contributions)

loadings = pd.DataFrame(
    pca.components_.T,
    index=X.columns,
    columns=[f"PC{i+1}" for i in range(pca.n_components_)]
)

important_features = loadings["PC1"].abs().sort_values(ascending=False)

print()
print("Top features in PC1 (largest absolute loadings):")
print(important_features.head(10))

plt.show()