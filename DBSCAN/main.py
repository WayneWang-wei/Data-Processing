import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import DBSCAN

# 生成資料
X, y = make_blobs(
    n_samples=250, n_features=2, centers=4, cluster_std=1, shuffle=True, random_state=40
)

# 調整參數
eps = 0.8  # 試著增加此值
min_samples = 5  # 試著調整此值

# 使用 DBSCAN 進行分群
dbscan = DBSCAN(eps=eps, min_samples=min_samples)
labels = dbscan.fit_predict(X)
clusters = dbscan.fit_predict(X)

# 繪製分群前的資料點散圖
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.scatter(X[:, 0], X[:, 1], c='blue', edgecolors='k', marker='o')
plt.title('Original Data')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')

# 繪製分群後的資料點散圖
plt.subplot(1, 2, 2)
noise = clusters == -1
plt.scatter(X[~noise, 0], X[~noise, 1], c=clusters[~noise], cmap='viridis', marker='o', label='Clustered Points')
plt.scatter(X[noise, 0], X[noise, 1], c='red', marker='x', label='Noise Points')
plt.title('DBSCAN Clustering Results')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()

# 顯示並儲存結果
plt.tight_layout()
plt.savefig('dbscan_clustering_results.jpg')
plt.show()
