# app.py
from flask import Flask, request, jsonify,render_template
import joblib

# Load model and vectorizer
model = joblib.load("SentimentAnalysis.pkl")
vectorizer = joblib.load("vectorizer.pkl")

app = Flask(__name__)

label_map = {
    0: "joy",
    1: "sadness",
    2: "anger",
    3: "fear",
    4: "surprise"
}
@app.route("/")
def home():
    return render_template('index.html')
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        text = data.get("text", "")

        text_tfidf = vectorizer.transform([text])
        prediction_num = model.predict(text_tfidf)[0]
        predicted_label = label_map[prediction_num]
        return jsonify({"predicted_emotion": predicted_label})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)
