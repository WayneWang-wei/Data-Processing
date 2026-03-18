import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
import pyfpgrowth

# 交易紀錄
transactions = [
    ['A', 'B'],
    ['B', 'C', 'D'],
    ['A', 'C', 'D', 'E'],
    ['A', 'D', 'E'],
    ['A', 'B', 'C'],
    ['A', 'B', 'C', 'D'],
    ['B', 'C'],
    ['A', 'B', 'C'],
    ['A', 'B', 'D'],
    ['B', 'C', 'E']
]

# 將交易資料轉換成 DataFrame
te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
df = pd.DataFrame(te_ary, columns=te.columns_)

print("原始資料:")
print(df)

# Apriori 分析
frequent_itemsets = apriori(df, min_support=0.2, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.7)

# 打印 Apriori 結果
print("\nApriori Frequent Patterns:")
print(frequent_itemsets)
print("\nApriori Association Rules:")
print(rules)

# FP-Tree 分析
patterns = pyfpgrowth.find_frequent_patterns(transactions, 2)
rules_fp = pyfpgrowth.generate_association_rules(patterns, 0.7)

# 打印 FP-Tree 結果
print("\nFP-Tree Frequent Patterns:")
print(patterns)
print("\nFP-Tree Association Rules:")
print(rules_fp)
