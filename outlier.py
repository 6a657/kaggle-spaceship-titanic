# Isolation Forest示例
from sklearn.ensemble import IsolationForest
from clean import load_and_clean_data
from kmean import kmeans_clustering
from IsolationForest import MyIsolationForest
def detect_outliers(train_df, features_for_outlier):
    X_outlier = train_df[features_for_outlier]
    #iso_forest = IsolationForest(contamination=0.05, random_state=42)
    iso_forest = MyIsolationForest(contamination=0.05, random_state=42)
    train_df['outlier'] = iso_forest.fit(X_outlier).predict(X_outlier)
    train_df['outlier'] = train_df['outlier'].map({1: 0, -1: 1})
    return train_df

import matplotlib.pyplot as plt
if __name__ == '__main__':
    train_df = load_and_clean_data()
    features = ['TotalExpenses', 'RoomService', 'FoodCourt', 'Spa', 'VRDeck', 'CryoSleep']
    train_df = kmeans_clustering(train_df, features)
    features_for_outlier = ['TotalExpenses', 'RoomService', 'FoodCourt', 'Spa', 'VRDeck']
    train_df = detect_outliers(train_df, features_for_outlier)
    plt.figure(figsize=(8,6))
    plt.scatter(train_df['FoodCourt'], train_df['TotalExpenses'], c=train_df['outlier'], cmap='viridis')
    plt.xlabel('FoodCourt')
    plt.ylabel('TotalExpenses')
    plt.title('Outliers of Comsumer')
    plt.colorbar(label='Cluster')
    plt.show()

