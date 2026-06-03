from flask import Flask, request, jsonify, render_template
import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ── Load saved model files ──────────────────────────────────
with open('tfidf_model.pkl', 'rb') as f:
    tfidf = pickle.load(f)

with open('tfidf_matrix.pkl', 'rb') as f:
    tfidf_matrix = pickle.load(f)

df = pd.read_csv('clean_products.csv')

# ── Recommendation Function ─────────────────────────────────
def recommend(product_name, rating_filter=None, top_n=10):
    user_vec = tfidf.transform([product_name.lower()])
    scores = cosine_similarity(user_vec, tfidf_matrix).flatten()
    top_indices = scores.argsort()[::-1][:50]
    results = df.iloc[top_indices].copy()
    results['similarity'] = scores[top_indices]
    results['similarity_pct'] = (results['similarity'] * 100).round(1)

    if rating_filter:
        filtered = results[results['ratings'] >= float(rating_filter)]
        if len(filtered) == 0:
            results['is_alternate'] = True
            return results.head(top_n).to_dict(orient='records')
        filtered['is_alternate'] = False
        return filtered.head(top_n).to_dict(orient='records')

    results['is_alternate'] = False
    return results.head(top_n).to_dict(orient='records')

# ── Routes ───────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def get_recommendations():
    data = request.json
    product = data.get('product', '')
    rating = data.get('rating', None)

    if not product:
        return jsonify({'error': 'Please enter a product name'}), 400

    results = recommend(product, rating)
    return jsonify({'results': results, 'query': product, 'rating': rating})

if __name__ == '__main__':
    app.run(debug=True)