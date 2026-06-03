import pandas as pd

df = pd.read_csv('clean_products.csv')

print("=" * 40)
print(f"Total Products: {len(df)}")

cat_count = df['category'].nunique()
print(f"Total Categories: {cat_count}")

print("=" * 40)
print("Top 10 Categories:")
print(df['category'].value_counts().head(10))

print("=" * 40)
print("Rating Distribution:")
print(df['ratings'].value_counts().sort_index())