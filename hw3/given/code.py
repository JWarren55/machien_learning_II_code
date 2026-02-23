import numpy as np
import matplotlib.pylab as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Lasso
from sklearn.metrics import f1_score

PATH = "../media/t10k-images-idx3-ubyte"
PATH_LABELS = '../media/t10k-labels-idx1-ubyte'

with open(PATH, 'rb') as f:
    data = f.read()
    
magic = int.from_bytes(data[:4], byteorder='big')
num = int.from_bytes(data[4:8], byteorder='big')
rows = int.from_bytes(data[8:12], byteorder='big')
cols = int.from_bytes(data[12:16], byteorder='big')
pixel = np.frombuffer(data, dtype=np.uint8, offset=16)

X = pixel.reshape((num, rows*cols))
X = X / X.max()

################################ question 5

pca_full = PCA()
pca_full.fit(X)

cumulative = np.cumsum(pca_full.explained_variance_ratio_)

k90 = np.searchsorted(cumulative, 0.90) + 1
print("PCA for 90%", k90)

pca = PCA(n_components=k90)
X_pca = pca = pca.fit_transform(X)
print("Trimmed PCA data shape", X_pca.shape)

kmeans_pca = KMeans(n_clusters=10, n_init="auto", random_state=0)
kmeans_pca.fit(X_pca)

print("Inertia after PCA + KMean:", kmeans_pca.inertia_)

plt.figure(figsize=(8,5))
plt.plot(np.arange(1, len(cumulative) + 1), cumulative)
plt.axhline(0.90, linestyle="--")
plt.axvline(k90, linestyle="--")
plt.xlabel("Number of principal components")
plt.ylabel("Cumulative explained variance")
plt.title("PCA cumulative explained variance (MNIST test set)")
plt.tight_layout()
# plt.show()

################################ print number

# print(X.shape)

# plt.imshow(X[13].reshape((rows, cols)), cmap='grey')
# plt.title("normalized image")
# plt.show()

##################################### question 4

with open(PATH_LABELS, "rb") as f:
    data_label = f.read()
    
magic_label = int.from_bytes(data_label[:4], byteorder="big")
num_label = int.from_bytes(data_label[4:8], byteorder="big")
y = np.frombuffer(data_label, dtype=np.uint8, offset=8)

kmeans = KMeans(n_init="auto", n_clusters=10, random_state=0)
kmeans.fit(X)

print("Inertia (sum of squared distances):", kmeans.inertia_)

 ################################### question 6
 
alpha = 0.0112
lasso = Lasso(alpha=alpha, max_iter=10000)
lasso.fit(X, y)

beta = lasso.coef_

nonzero_count = np.sum(beta != 0)

print("Number of non-zero coefficients:", nonzero_count)

X_lasso = X[:, beta != 0]

print("New shape after Lasso", X_lasso.shape)

kmeans_lasso = KMeans(n_clusters=10, n_init="auto", random_state=0)
kmeans_lasso.fit(X_lasso)

print("Inertia after Lasso feature selection:", kmeans_lasso.inertia_)

#################################### question 7

def cluster_f1(kmeans, X, y):
    cluster_labels = kmeans.labels_
    mapped_labels = np.zeros_like(cluster_labels)
    
    for cluster_id in range(10):
        mask = cluster_labels == cluster_id
        
        if np.sum(mask) == 0:
            continue
        
        true_labels = y[mask]
        
        counts = np.bincount(true_labels)
        majority_label = np.argmax(counts)
        
        mapped_labels[mask] = majority_label
    return f1_score(y, mapped_labels, average="macro")

f1_original = cluster_f1(kmeans, X, y)
f1_pca = cluster_f1(kmeans_pca, X_pca, y)
f1_lasso = cluster_f1(kmeans_lasso, X_lasso, y)

print("F1 (Original):", f1_original)
print("F1 (PCA):", f1_pca)
print("F1 (Lasso):", f1_lasso)