import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from clean import load_and_clean_data
from kmean import kmeans_clustering
from FPTree import custom_fpgrowth, custom_association_rules

def mining(train_df):
    bool_features = ['CryoSleep', 'VIP',  'HighExpenses', 'Young']
    X_bool = train_df[bool_features].astype(bool)
# 频繁项集
    frequent_itemsets = apriori(X_bool, min_support=0.1, use_colnames=True)
# 关联规则
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)
    itemsets_2 = frequent_itemsets[
        (frequent_itemsets['itemsets'].apply(lambda x: len(x) == 2)) &
        (frequent_itemsets['support'] >= 0.1)
    ]
    print(itemsets_2)
    for idx, row in itemsets_2.iterrows():
        items = list(row['itemsets'])
        feature_name = '_'.join(items)
        train_df[feature_name] = train_df[items].all(axis=1).astype(int)
    feature = []
    print("添加的新特征：", [ '_'.join(list(row['itemsets'])) for idx, row in itemsets_2.iterrows() ])
    feature.extend([ '_'.join(list(row['itemsets'])) for idx, row in itemsets_2.iterrows()])
    return train_df, feature


def mining_fp_growth(train_df):
    bool_features = ['CryoSleep', 'VIP', 'HighExpenses', 'Young', 'Transported']
    X_bool = train_df[bool_features].astype(bool)
    transactions = []
    for _, row in X_bool.iterrows():
        transaction = []
        for col in X_bool.columns:
            if row[col]: 
                transaction.append(col)
        transactions.append(transaction)
    # 挖掘频繁项集
    frequent_itemsets = custom_fpgrowth(transactions, min_support_ratio=0.1)
    rules = custom_association_rules(frequent_itemsets, metric="lift", min_threshold=0.1)
    # 长度为2，lift>=0.1
    itemsets_2 = frequent_itemsets[
        (frequent_itemsets['itemsets'].apply(lambda x: len(x) == 2)) &
        (frequent_itemsets['support'])
    ]
    print("FP-Growth Frequent Itemsets (2-itemsets):")
    print(itemsets_2)
    print(rules.head())

    # 在DataFrame加入2项集
    for i in range(1):
        items = list(['Young', 'CryoSleep'])
        feature_name = '_'.join(items)
        train_df[feature_name] = train_df[items].all(axis=1).astype(int)

    # 记录新特征
    # feature = ['_'.join(list(row['itemsets'])) for idx, row in itemsets_2.iterrows()]
    feature = ['Young_CryoSleep']
    print("添加的新特征：", feature)

    return train_df, feature

def add_mining_fp_feature(test_df):
    for i in range(1):
        items = list(['Young', 'CryoSleep'])
        feature_name = '_'.join(items)
        test_df[feature_name] = test_df[items].all(axis=1).astype(int)
    return test_df

from outlier import detect_outliers
if __name__ == '__main__':
    train_df = load_and_clean_data()
    train_df = kmeans_clustering(train_df, ['TotalExpenses', 'RoomService', 'FoodCourt', 'Spa', 'VRDeck', 'CryoSleep'])
    features_for_outlier = ['Age', 'TotalExpenses', 'CryoSleep', 'RoomService', 'Cluster', 'FoodCourt']
    train_df = detect_outliers(train_df, features_for_outlier)
    train_df, feature = mining_fp_growth(train_df)
