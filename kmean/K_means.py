import matplotlib.pyplot as plt 
from sklearn.datasets import make_blobs 
from sklearn.cluster import KMeans 
import numpy as np


# create instances
# X: attribute values
# y: group label

def plot(data,center):  #根據目前的分群狀況硬出圖形
    for cluster_index, cluster in enumerate(data):
    # 將群的所有點拆分為 x 和 y 座標
        x_values = [point[0] for point in cluster]
        y_values = [point[1] for point in cluster]

        # 使用不同顏色繪製每個群的散點圖
        plt.scatter(x_values, y_values, label=f'Cluster {cluster_index + 1}')

    x_values = [point[0] for point in center]
    y_values = [point[1] for point in center]

    plt.scatter(x_values, y_values,s=250, marker='*', color='yellow',edgecolor='black',label='centroids')

    # 添加標題和標籤
    plt.title('cluster')
    plt.xlabel('X-axis')
    plt.ylabel('Y-axis')

    # 顯示圖例
    plt.legend()

    # 顯示圖表
    plt.show()


def find_new_center(cluster_list):  #輸入目前每個群內的所有點 可以找出新的中心
    new_center = []
    for cluster_posi in cluster_list:
        sumx = 0
        sumy = 0
        for posi in cluster_posi:
            sumx += posi[0]
            sumy += posi[1]
        meanX = sumx / len(cluster_posi)
        meanY = sumy / len(cluster_posi)
        new_center.append([meanX,meanY])

    return new_center


def find_dis(posi1,posi2):   #輸入兩個座標 可以返還兩者的距離
    dx = posi1[0] - posi2[0]
    dy = posi1[1] - posi2[1]
    dx = pow(dx,2)
    dy = pow(dy,2)

    return pow(dx+dy,0.5) 

def find_close_cluster(center,all_point):#根據目前的中心位置 分配所有點到距離自己最近的中心

    out_cluster_list = []
    for i in range(len(center)):
        out_cluster_list.append([])#先把有幾個中心的list建好

    for posi in all_point:#去地回每一個位置
        close_cen = 0 #紀錄該座標最靠近哪個中心
        min_dis = float('inf') #紀錄最小距離的地方 初始化為inf
        for i in range(len(center)):  #去看每一個終點
            dis = find_dis(center[i],posi)
            if dis < min_dis:
                close_cen = i    #找到最近的中心
                min_dis = dis
           

        out_cluster_list[close_cen].append(posi)  #把這個點分到這個中心

    return out_cluster_list
            

X, y = make_blobs(
   n_samples = 250, n_features=2, #資料 特徵
   centers=4, cluster_std=1,  #分幾群 亂程度(標準差)
   shuffle=True, random_state=0 #是否亂序 亂數種子
)
#print(X)
#plot([X])
cluster_num = 4 #想要生成多少群


center_position  = [] #儲存目前的中心的位置

for i in range(cluster_num): 
    center_position.append(X[i]) #想要生成幾群就一開始分幾個點
 
cluster_list = [] #先預設為空
i = 0

while i < 400:
    
    cluster_list = find_close_cluster(center_position,X) #分好群
    center_position = find_new_center(cluster_list)  #找到新中心
    i+=1 #為了公平 使用iter

plot(cluster_list,center_position)












