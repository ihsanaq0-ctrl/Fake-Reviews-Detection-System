from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import joblib
import numpy as np
from transformers import BertTokenizer, BertModel
import torch
import re
import string
from nltk.corpus import stopwords
import nltk
import os

nltk.download('stopwords')
# Download stopwords if not already present
try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download('stopwords')
    stop_words = set(stopwords.words("english"))

# Text cleaning function (same as in training)
def clean_text(text):
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join(w for w in text.split() if w not in stop_words)

# Embedding function (same as in training)
def embed(texts, tokenizer, bert):
    embs = []
    for txt in texts:
        inputs = tokenizer(txt, return_tensors="pt", truncation=True, padding=True, max_length=128)
        with torch.no_grad():
            out = bert(**inputs)
        embs.append(out.last_hidden_state.mean(dim=1).squeeze().numpy())
    return np.vstack(embs)

# Load model and BERT
MODEL_PATH = "xgb_model.pkl"
model = joblib.load(MODEL_PATH)
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
bert = BertModel.from_pretrained("bert-base-uncased")
bert.eval()

app = Flask(__name__)
CORS(app)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "review" not in data:
        return jsonify({"error": "Missing review field"}), 400
    raw_text = data["review"]
    cleaned = clean_text(raw_text)
    emb = embed([cleaned], tokenizer, bert)
    pred = model.predict(emb)[0]
    proba = float(model.predict_proba(emb)[0][1])
    result = {
        "prediction": "Fake" if pred == 1 else "Real",
        "probability": proba
    }
    return jsonify(result)
from flask import send_file

@app.route("/")
def home():
    return send_file(os.path.join(os.path.dirname(__file__), "index.html"))
if __name__ == "__main__":
    app.run(debug=True)
