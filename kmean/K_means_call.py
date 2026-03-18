import matplotlib.pyplot as plt 
from sklearn.datasets import make_blobs 
from sklearn.cluster import KMeans 

X, y = make_blobs(
   n_samples = 250, n_features=2, #資料 特徵
   centers=4, cluster_std=1,  #分幾群 亂程度(標準差)
   shuffle=True, random_state=0 #是否亂序 亂數種子
)
#印初始資料
# km = KMeans( 
#     n_clusters=1, init='random', n_init=10, max_iter=400, tol=1e-04, random_state=0  #呼叫kmean函數  設定分4群 iter設400
# )
# y_km = km.fit_predict(X) #紀錄分群結果 
# plt.scatter( X[y_km == 0, 0], X[y_km == 0, 1], s=50, c='lightgreen', marker='s', edgecolor='gray', label='cluster 1')

km = KMeans(
    n_clusters=4, init='random', n_init=10, max_iter=400, tol=1e-04, random_state=0  #呼叫kmean函數  設定分4群 iter設400
)
y_km = km.fit_predict(X) #紀錄分群結果 

plt.scatter( X[y_km == 0, 0], X[y_km == 0, 1], s=50, c='lightgreen', marker='s', edgecolor='gray', label='cluster 1')
plt.scatter( X[y_km == 1, 0], X[y_km == 1, 1], s=50, c='orange', marker='o', edgecolor='gray', label='cluster 2')
plt.scatter( X[y_km == 2, 0], X[y_km == 2, 1], s=50, c='lightblue', marker='v', edgecolor='gray', label='cluster 3')
plt.scatter( X[y_km == 3, 0], X[y_km == 3, 1], s=50, c='blue', marker='^', edgecolor='gray', label='cluster 4')  #去劃出四群

# Draw the centroids
plt.scatter(
km.cluster_centers_[:, 0], km.cluster_centers_[:, 1], s=250, marker='*', c='red', edgecolor='gray', label='centroids'  #畫出中心
)
plt.legend(scatterpoints=1)
plt.grid()
plt.show()