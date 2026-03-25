from clean import load_and_clean_data
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist

class MyKMeans:
    def __init__(self, k=3, max_iter=200, random_state=42): 
        self.k = k
        self.max_iter = max_iter
        self.random_state = random_state
    def fit(self, X):
        np.random.seed(self.random_state)
        self.centers = X[np.random.choice(X.shape[0], self.k, replace=False)]
        prev_sse = np.inf
        for _ in range(self.max_iter):
            distances = cdist(X, self.centers, 'euclidean')
            self.labels = np.argmin(distances, axis=1)
            new_centers = np.array([X[self.labels == i].mean(axis=0) for i in range(self.k)])
            self.sse = np.sum([np.sum((X[self.labels == i] - new_centers[i]) ** 2) for i in range(self.k)])
            if abs(prev_sse - self.sse) < 1e-5:
                break
            self.centers = new_centers
            prev_sse = self.sse
        return self

def kmeans_clustering(train_df, features):
    #print(train_df.isnull().sum())
    X = train_df[features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kmeans = MyKMeans(k=3, max_iter=200, random_state=42).fit(X_scaled)
    train_df['Cluster'] = kmeans.labels
    return train_df

import matplotlib.pyplot as plt
if __name__ == '__main__':
    train_df = load_and_clean_data()
    features = ['TotalExpenses', 'RoomService', 'FoodCourt', 'Spa', 'VRDeck', 'CryoSleep']
    train_df = kmeans_clustering(train_df, features)
    plt.figure(figsize=(8,6))
    plt.scatter(train_df['Age'], train_df['TotalExpenses'], c=train_df['Cluster'], cmap='viridis')
    plt.xlabel('CryoSleep')
    plt.ylabel('TotalExpenses')
    plt.title('Clusters of Passengers')
    plt.colorbar(label='Cluster')
    plt.show()



