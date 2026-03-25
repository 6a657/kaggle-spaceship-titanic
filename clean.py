import pandas as pd

# 读取数据
def check_data(train_df):
    # 检查 VIP
    print("VIP 列的取值统计：")
    print(train_df['VIP'].value_counts(dropna=False))   # 显示每种值以及缺失值

    print("\nVIP 列的唯一值：")
    print(train_df['VIP'].unique())

    print("\nCryoSleep 列的唯一值：")
    print(train_df['CryoSleep'].unique())

    print("\nHomePlanet 列的唯一值：")
    print(train_df['HomePlanet'].unique())

    print("\nDestination 列的唯一值：")
    print(train_df['Destination'].unique())

    print("\nSide 列的唯一值：")
    print(train_df['Side'].unique())

    print("\nDeck 列的唯一值：")
    print(train_df['Deck'].unique())

def divide_data(train_df, string):
    q1 = train_df[string].quantile(0.80)
    q2 = train_df[string].quantile(0.85)
    q3 = train_df[string].quantile(0.90)
    bins = [-float('inf'), q1, q2, q3, float('inf')]
    train_df[string + '_bin'] = pd.cut(train_df[string], bins=bins, labels=["low "+string, "medium "+string, "high "+string, "very high "+string], include_lowest=True)
    return train_df

def load_and_clean_data():
    train_df = pd.read_csv('train.csv')
    for col in ['HomePlanet', 'Cabin', 'Destination', 'Name', 'CryoSleep', 'VIP']:
        train_df[col] = train_df[col].fillna('Missing')
    train_df['Age'] = train_df['Age'].fillna(train_df['Age'].median())
    #train_df['Age'] = train_df['Age'].fillna(-1)
    expense_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    for col in expense_cols:
        train_df[col] = train_df[col].fillna(-1)

# Cabin 拆分
    cabin_split = train_df['Cabin'].str.split('/', expand=True)
    train_df['Deck'] = cabin_split[0].fillna('Missing')
    train_df['CabinNum'] = pd.to_numeric(cabin_split[1], errors='coerce').fillna(-1)
    train_df['Side'] = cabin_split[2].fillna('Missing')

# 转化为数值
    train_df['CryoSleep'] = train_df['CryoSleep'].astype(str).map({'True': 1, 'False': 0, 'Missing': -1, 'NaN': -1})
    train_df['VIP'] = train_df['VIP'].astype(str).map({'True': 1, 'False': 0, 'Missing': -1, 'NaN': -1})
    train_df['HomePlanet'] = train_df['HomePlanet'].astype(str).map({'Europa': 1, 'Earth': 2, 'Mars': 3, 'Missing': -1})
    train_df['Destination'] = train_df['Destination'].astype(str).map({'TRAPPIST-1e': 1, 'PSO J318.5-22': 2, '55 Cancri e': 3, 'Missing': -1})
    train_df['Side'] = train_df['Side'].astype(str).map({'P': 1, 'S': 2, 'Missing': -1})
    train_df['Deck'] = train_df['Deck'].astype(str).map({'Missing': -1, 'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7, 'T': 8})

# 构造总消费
    train_df['TotalExpenses'] = train_df[expense_cols].sum(axis=1)
    train_df['HighExpenses'] = (train_df['TotalExpenses'] > train_df['TotalExpenses'].median()).astype(int)
    train_df['Young'] = (train_df['Age']>train_df['Age'].median()).astype(int)
    mask = (train_df['TotalExpenses'] == 0) & (train_df['CryoSleep'] == -1)
    train_df.loc[mask, 'CryoSleep'] = 1
    return train_df


def _load_and_clean_data(train_df):
# 分类特征填充
    for col in ['HomePlanet', 'Cabin', 'Destination', 'Name', 'CryoSleep', 'VIP']:
        train_df[col] = train_df[col].fillna('Missing')

# 数值特征填充
    train_df['Age'] = train_df['Age'].fillna(train_df['Age'].median())
    #train_df['Age'] = train_df['Age'].fillna(-1)

    expense_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    for col in expense_cols:
        train_df[col] = train_df[col].fillna(0)

# Cabin 拆分
    cabin_split = train_df['Cabin'].str.split('/', expand=True)
    train_df['Deck'] = cabin_split[0].fillna('Missing')
    train_df['CabinNum'] = pd.to_numeric(cabin_split[1], errors='coerce').fillna(-1)
    train_df['Side'] = cabin_split[2].fillna('Missing')

# 布尔值映射
    train_df['CryoSleep'] = train_df['CryoSleep'].astype(str).map({'True': 1, 'False': 0, 'Missing': -1, 'NaN': -1})
    train_df['VIP'] = train_df['VIP'].astype(str).map({'True': 1, 'False': 0, 'Missing': -1, 'NaN': -1})
    train_df['HomePlanet'] = train_df['HomePlanet'].astype(str).map({'Europa': 1, 'Earth': 2, 'Mars': 3, 'Missing': -1})
    train_df['Destination'] = train_df['Destination'].astype(str).map({'TRAPPIST-1e': 1, 'PSO J318.5-22': 2, '55 Cancri e': 3, 'Missing': -1})
    train_df['Side'] = train_df['Side'].astype(str).map({'P': 1, 'S': 2, 'Missing': -1})
    train_df['Deck'] = train_df['Deck'].astype(str).map({'Missing': -1, 'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7, 'T': 8})
# 总消费
    train_df['TotalExpenses'] = train_df[expense_cols].sum(axis=1)
    train_df['HighExpenses'] = (train_df['TotalExpenses'] > train_df['TotalExpenses'].median()).astype(int)
    train_df['Young'] = (train_df['Age'] < train_df['Age'].median()).astype(int)
    mask = (train_df['TotalExpenses'] == 0) & (train_df['CryoSleep'] == -1)
    train_df.loc[mask, 'CryoSleep'] = 1
    return train_df

if __name__ == '__main__':
    train_df = load_and_clean_data()
    check_data(train_df)
    train_df.to_csv('train_clean.csv', index=False)

