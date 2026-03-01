from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# Load the dataset
df = pd.read_csv('D:/product-recommendation-system/data/sales_data_500_with_categories.csv')

# Clean the column names (if necessary, strip spaces)
df.columns = df.columns.str.strip()

# Print column names to check if they are correct
print("Columns in the dataset:", df.columns)

# Data Preprocessing
df.dropna(inplace=True)
df['timestamp'] = pd.to_datetime(df['timestamp'])

# Convert 'category' to numeric values using factorize
df['category'] = pd.factorize(df['category'])[0]

# Scaling numerical features
scaler = StandardScaler()
df[['unit_price', 'total_bill']] = scaler.fit_transform(df[['unit_price', 'total_bill']])

# Prepare features for similarity calculation
features = df[['unit_price', 'category', 'total_bill']]

# Compute cosine similarity matrix
similarity_matrix = cosine_similarity(features)

# Recommend products based on cosine similarity
def recommend_products(product_id, similarity_matrix, top_n=5):
    try:
        # Get index of the selected product
        idx = df[df['product_id'] == product_id].index[0]
        similarity_scores = list(enumerate(similarity_matrix[idx]))
        similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

        # Get top N recommendations
        top_recommendations = [i[0] for i in similarity_scores[1:top_n + 1]]

        return df.iloc[top_recommendations][['product_id', 'product_name', 'category', 'unit_price']]
    except Exception as e:
        print(f"Error: {e}")
        return pd.DataFrame()  # Return an empty DataFrame in case of error

# Route for the home page
@app.route('/')
def index():
    products = df[['product_id', 'product_name']].to_dict(orient='records')
    return render_template('index.html', products=products)

# Route for recommendations
@app.route('/recommend', methods=['POST'])
def recommend():
    try:
        selected_product = request.form['product_id']
        recommended = recommend_products(int(selected_product), similarity_matrix)

        # Check if we have recommendations to return
        if recommended.empty:
            return jsonify({"error": "No recommendations found"})

        recommendations = recommended.to_dict(orient='records')
        return jsonify(recommendations)

    except Exception as e:
        print(f"Error in recommendation process: {e}")
        return jsonify({"error": "An error occurred while fetching recommendations"})

if __name__ == '__main__':
    app.run(debug=True)