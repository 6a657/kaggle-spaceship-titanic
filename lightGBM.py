import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import optuna
from lightgbm import early_stopping, log_evaluation
def gen_model(train_df, features_for_classification):
    X = train_df[features_for_classification]
    X = pd.get_dummies(X, columns=['Cluster'], prefix='Cluster')
    X = pd.get_dummies(X, columns=['Destination'], prefix='Destination')
    X = pd.get_dummies(X, columns=['HomePlanet'], prefix='HomePlanet')
    X = pd.get_dummies(X, columns=['Side'], prefix='Side')
    X = pd.get_dummies(X, columns=['Deck'], prefix='Deck')
    
    train_columns = X.columns
    y = train_df['Transported'].astype(int)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.5, random_state=42, stratify=y
    )

    def objective(trial):
        param = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'boosting_type': 'gbdt',
            'verbosity': -1,
            'n_estimators': 5000,
            'learning_rate': trial.suggest_loguniform('learning_rate', 0.005, 0.3),
            'max_depth': trial.suggest_int('max_depth', 4, 15),
            'num_leaves': trial.suggest_int('num_leaves', 4, 256),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 1.0),
            'min_child_samples': trial.suggest_int('min_child_samples', 8, 120),
            'random_state': 42
        }
        
        clf = lgb.LGBMClassifier(**param)
        clf.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric='binary_logloss',
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(0)
            ]
        )
        y_pred = clf.predict(X_val)
        accuracy = accuracy_score(y_val, y_pred)
        return 1.0 - accuracy

    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=100, timeout=600)
    print("Best hyperparameters:", study.best_params)
    print("Best validation accuracy:", 1.0 - study.best_value)

    best_params = study.best_params
    best_params.update({
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'verbosity': -1,
        'n_estimators': 5000,
        'random_state': 42
    })
    best_clf = lgb.LGBMClassifier(**best_params)
    best_clf.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric='binary_logloss',
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=True),
            lgb.log_evaluation(50)
        ]
    )

    y_pred = best_clf.predict(X_val)
    print("Final Accuracy:", accuracy_score(y_val, y_pred))
    print(classification_report(y_val, y_pred))

    importances = best_clf.feature_importances_
    for name, importance in zip(X.columns, importances):
        print(f"{name}: {importance:.4f}")

    return best_clf, train_columns


def predict(clf, test_df, train_columns, features_for_classification):
    x = test_df[features_for_classification]
    x = pd.get_dummies(x, columns=['Cluster'], prefix='Cluster')
    x = pd.get_dummies(x, columns=['Destination'], prefix='Destination')
    x = pd.get_dummies(x, columns=['HomePlanet'], prefix='HomePlanet')
    x = pd.get_dummies(x, columns=['Side'], prefix='Side')
    x = pd.get_dummies(x, columns=['Deck'], prefix='Deck')
    #x = pd.get_dummies(x, columns=['VIP'], prefix='VIP')
    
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
