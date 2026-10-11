from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np

iris = load_iris()
X = iris.data
y = iris.target

colors = ['red', 'lime', 'black']
plt.figure(figsize=(12, 4))

# Real Plot
plt.subplot(1, 3, 1)
plt.scatter(X[:, 2], X[:, 3], c=np.array(colors)[y])
plt.title("Real")

# K-Means
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(X)
plt.subplot(1, 3, 2)
plt.scatter(X[:, 2], X[:, 3],
            c=np.array(colors)[kmeans.labels_])
plt.title("K-Means")

# GMM
X_scaled = StandardScaler().fit_transform(X)
gmm = GaussianMixture(n_components=3, random_state=42)
clusters = gmm.fit_predict(X_scaled)
plt.subplot(1, 3, 3)
plt.scatter(X[:, 2], X[:, 3], c=np.array(colors)[clusters])
plt.title("GMM")
plt.show()
