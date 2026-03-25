from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from clean import load_and_clean_data
from kmean import kmeans_clustering
import pandas as pd
# 选择用于分类的特征（包括Cluster）
# HomePlanet,CryoSleep,Cabin,Destination,Age,VIP,RoomService,FoodCourt,ShoppingMall,Spa,VRDeck,Name,Transported,Deck,CabinNum,Side,TotalExpenses
def gen_model(train_df, features_for_classification):
    X = train_df[features_for_classification]
    X = pd.get_dummies(X, columns=['Cluster'], prefix='Cluster')
    X = pd.get_dummies(X, columns=['Destination'], prefix='Destination')
    X = pd.get_dummies(X, columns=['HomePlanet'], prefix='HomePlanet')
    X = pd.get_dummies(X, columns=['VIP'], prefix='VIP')
    train_columns = X.columns 
    y = train_df['Transported'].astype(int) 

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.5, random_state=42)
    clf = RandomForestClassifier(n_estimators=50, max_depth=12, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_val)
    print("Accuracy:", accuracy_score(y_val, y_pred))
    print(classification_report(y_val, y_pred))
    importances = clf.feature_importances_
    for name, importance in zip(X.columns, importances):
        print(f"{name}: {importance:.4f}")
    return clf, train_columns

def predict(clf, test_df, train_columns, features_for_classification):
    x = test_df[features_for_classification]
    x = pd.get_dummies(x, columns=['Cluster'], prefix='Cluster')
    x = pd.get_dummies(x, columns=['Destination'], prefix='Destination')
    x = pd.get_dummies(x, columns=['HomePlanet'], prefix='HomePlanet')
    x = pd.get_dummies(x, columns=['VIP'], prefix='VIP')
# 补齐测试集的列，缺的补 0，多的删除
    for col in train_columns:
        if col not in x.columns:
            x[col] = 0 
    x = x[train_columns]  # 保证列的顺序一致
    y = clf.predict(x)
    test_df['Transported'] = y
    test_df['Transported'] = test_df['Transported'].astype(int).map({0: 'False', 1: 'True'})
    test_df[['PassengerId', 'Transported']].to_csv('submission.csv', index=False)
    return test_df
