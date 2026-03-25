import pandas as pd
from collections import defaultdict, namedtuple
from clean import load_and_clean_data

class FPTreeNode:
    def __init__(self, item, count, parent):
        self.item = item
        self.count = count 
        self.parent = parent 
        self.children = {} 
        self.link = None  
    def increment(self, count):
        self.count += count

def build_fp_tree(transactions, min_support):
    item_counts = defaultdict(int)
    for transaction in transactions:
        for item in transaction:
            item_counts[item] += 1
    item_counts = {item: count for item, count in item_counts.items() if count >= min_support}
    if not item_counts:
        return None, None
    header_table = {item: [count, None] for item, count in item_counts.items()}

    root = FPTreeNode(None, 1, None)

    for transaction in transactions:
        filtered_items = [item for item in transaction if item in item_counts]
        sorted_items = sorted(filtered_items, key=lambda x: (-item_counts[x], x))  # 频繁项排序
        current_node = root
        for item in sorted_items:
            if item not in current_node.children:
                new_node = FPTreeNode(item, 1, current_node)
                current_node.children[item] = new_node

                if header_table[item][1] is None:
                    header_table[item][1] = new_node
                else:
                    last_node = header_table[item][1]
                    while last_node.link:
                        last_node = last_node.link
                    last_node.link = new_node
            else:
                current_node.children[item].increment(1)
            current_node = current_node.children[item]

    return root, header_table

def mine_fp_tree(header_table, prefix, frequent_itemsets, min_support):
    sorted_items = sorted(header_table.items(), key=lambda x: x[1][0])

    for item, (count, node) in sorted_items:
        new_prefix = prefix + [item]
        frequent_itemsets.append((frozenset(new_prefix), count))
        conditional_patterns = []
        while node:
            path = []
            parent = node.parent
            while parent and parent.item is not None:
                path.append(parent.item)
                parent = parent.parent
            if path:
                conditional_patterns.append((path[::-1], node.count))
            node = node.link
        cond_tree, cond_header = build_conditional_fp_tree(conditional_patterns, min_support)
        if cond_header:
            mine_fp_tree(cond_header, new_prefix, frequent_itemsets, min_support)

def build_conditional_fp_tree(conditional_patterns, min_support):
    conditional_transactions = []
    for path, count in conditional_patterns:
        transaction = []
        for item in path:
            transaction.append(item)
        for _ in range(count):
            conditional_transactions.append(transaction)
    return build_fp_tree(conditional_transactions, min_support)

def custom_fpgrowth(df_value, min_support_ratio=0.1):
    transactions = df_value
    transactions = [[str(item) for item in transaction if pd.notna(item)] for transaction in transactions]
    min_support = int(min_support_ratio * len(transactions))
    root, header_table = build_fp_tree(transactions, min_support)

    frequent_itemsets = []
    mine_fp_tree(header_table, [], frequent_itemsets, min_support)

    result = pd.DataFrame([
        {'support': support / len(transactions), 'itemsets': itemset}
        for itemset, support in frequent_itemsets
    ])
    return result.sort_values(by='support', ascending=False).reset_index(drop=True)


import pandas as pd
from itertools import combinations

def custom_association_rules(frequent_itemsets_df, metric="confidence", min_threshold=0.7):
    support_dict = {
        frozenset(itemset): support for itemset, support in zip(frequent_itemsets_df['itemsets'], frequent_itemsets_df['support'])
    }
    rules = []
    for itemset in support_dict:
        if len(itemset) < 2:
            continue  
        for i in range(1, len(itemset)):
            for antecedent in combinations(itemset, i):
                antecedent = frozenset(antecedent)
                consequent = itemset - antecedent
                if not consequent:
                    continue

                support_itemset = support_dict[itemset]
                support_antecedent = support_dict.get(antecedent, 0)
                support_consequent = support_dict.get(consequent, 0)
                if support_antecedent == 0:
                    continue

                confidence = support_itemset / support_antecedent
                lift = confidence / support_consequent if support_consequent > 0 else 0
                metric_value = confidence if metric == "confidence" else lift
                if metric_value >= min_threshold:
                    rules.append({
                        'antecedents': antecedent,
                        'consequents': consequent,
                        'support': support_itemset,
                        'confidence': confidence,
                        'lift': lift
                    })
    rules_df = pd.DataFrame(rules)
    if not rules_df.empty and metric in rules_df.columns:
        return rules_df.sort_values(by=metric, ascending=False).reset_index(drop=True)
    else:
        return rules_df.reset_index(drop=True)


