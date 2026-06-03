import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity

# Load model
with open('tfidf_model.pkl', 'rb') as f:
    tfidf = pickle.load(f)
with open('tfidf_matrix.pkl', 'rb') as f:
    tfidf_matrix = pickle.load(f)

df = pd.read_csv('clean_products.csv')

def recommend(product_name, rating_filter=None, top_n=10):
    user_vec = tfidf.transform([product_name.lower()])
    scores = cosine_similarity(user_vec, tfidf_matrix).flatten()
    top_indices = scores.argsort()[::-1][:50]
    results = df.iloc[top_indices].copy()
    results['similarity'] = scores[top_indices]
    if rating_filter:
        filtered = results[results['ratings'] >= float(rating_filter)]
        if len(filtered) > 0:
            return filtered.head(top_n)
    return results.head(top_n)

# ── Test Cases ──────────────────────────────────────────────
test_cases = [
    ("laptop", 4.0, "laptop"),
    ("headphones", 4.0, "headphones"),
    ("smart watch", 4.0, "watch"),
    ("shoes", 4.0, "shoes"),
    ("speaker", 4.0, "speaker"),
    ("camera", 4.0, "camera"),
    ("mobile phone", 4.0, "phone"),
    ("gym bag", 4.0, "gym"),
    ("refrigerator", 4.0, "refrigerator"),
    ("dress", 4.0, "dress"),
]

correct = 0
total = len(test_cases)

print("=" * 60)
print("TESTING RECOMMENDATIONS")
print("=" * 60)

for product, rating, keyword in test_cases:
    results = recommend(product, rating)
    # Check if keyword appears in any result
    found = results['product_name'].str.lower().str.contains(keyword).any()
    status = "✅ PASS" if found else "❌ FAIL"
    if found:
        correct += 1
    print(f"{status} | Search: '{product}' | Keyword '{keyword}' found: {found}")

print("=" * 60)
print(f"Accuracy: {correct}/{total} = {(correct/total)*100:.1f}%")
print("=" * 60)