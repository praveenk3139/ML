import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

data = load_iris()
X = data.data

kmeans = KMeans(n_clusters=3, random_state=42)
k = kmeans.fit_predict(X)

X_scaled = StandardScaler().fit_transform(X)
gmm = GaussianMixture(n_components=3, random_state=42)
e = gmm.fit_predict(X_scaled)

plt.subplot(1, 2, 1)
plt.scatter(X[:, 2], X[:, 3], c=k)
plt.title("K-Means")

plt.subplot(1, 2, 2)
plt.scatter(X[:, 2], X[:, 3], c=e)
plt.title("EM - GMM")

plt.show()
