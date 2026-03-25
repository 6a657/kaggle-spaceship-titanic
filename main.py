from clean import load_and_clean_data, _load_and_clean_data
from kmean import kmeans_clustering
from outlier import detect_outliers
#from lightGBM import gen_model, predict
#from decisionTree import gen_model, predict, show_tree
#from random_forest import gen_model, predict
from mining import mining_fp_growth, add_mining_fp_feature
import pandas as pd

#! 修改下面变量来选择要使用的模型
useDesicionTree = False
showDesicionTree = False
useRandomForest = False
useLightGBM = True
if useDesicionTree:
    from decisionTree import gen_model, predict, show_tree
elif useRandomForest:
    from random_forest import gen_model, predict
elif useLightGBM:
    from lightGBM import gen_model, predict
else:
    print("请选择一个算法")
    exit(-1)



train_df = load_and_clean_data()
features = ['TotalExpenses', 'RoomService', 'FoodCourt', 'Spa', 'VRDeck', 'CryoSleep']
train_df = kmeans_clustering(train_df, features)
features_for_outlier = ['Age', 'TotalExpenses', 'CryoSleep', 'RoomService', 'Cluster', 'FoodCourt']
train_df = detect_outliers(train_df, features_for_outlier)
features_for_classification = ['Age', 'TotalExpenses', 'CryoSleep', 'VIP', 'Cluster', 'Destination', 'HomePlanet', 'RoomService', 
                               'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'CabinNum', 'Side', 'Deck', 'outlier', 'Young']
train_df, show = mining_fp_growth(train_df)
for i in show:
    features_for_classification.append(i)

model, train_columns = gen_model(train_df, features_for_classification) 
# 展示树结构（如果使用desicionTree算法）
if useDesicionTree and showDesicionTree:
    show_tree(model, train_columns)

test_df = pd.read_csv('test.csv')
test_df = _load_and_clean_data(test_df)
test_df = kmeans_clustering(test_df, features)
test_df = detect_outliers(test_df, features_for_outlier)
test_df = add_mining_fp_feature(test_df)
test_df = predict(model, test_df, train_columns, features_for_classification)

