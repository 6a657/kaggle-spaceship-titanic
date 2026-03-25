from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

import matplotlib.pyplot as plt

def show_tree(clf, columns):
    plt.figure(figsize=(16, 10))
    plot_tree(clf, feature_names=columns, class_names=['No', 'Yes'], filled=True)
    plt.title("Decision Tree for Customer Churn")
    plt.show()

def gen_model(train_df, features_for_classification):
    X = train_df[features_for_classification]
    X = pd.get_dummies(X, columns=['Cluster'], prefix='Cluster')
    X = pd.get_dummies(X, columns=['Destination'], prefix='Destination')
    X = pd.get_dummies(X, columns=['HomePlanet'], prefix='HomePlanet')
    X = pd.get_dummies(X, columns=['VIP'], prefix='VIP')
    
    train_columns = X.columns
    y = train_df['Transported'].astype(int)
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.5, random_state=42)
    clf = DecisionTreeClassifier(max_depth=5, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_val)
    print("Accuracy:", accuracy_score(y_val, y_pred))
    print(classification_report(y_val, y_pred,digits=4))
    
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
    
    for col in train_columns:
        if col not in x.columns:
            x[col] = 0
    x = x[train_columns]
    
    y = clf.predict(x)
    test_df['Transported'] = y
    test_df['Transported'] = test_df['Transported'].astype(int).map({0: 'False', 1: 'True'})
    test_df[['PassengerId', 'Transported']].to_csv('submission.csv', index=False)
    return test_df



