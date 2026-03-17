import tkinter as tk
from tkinter import messagebox
import joblib
import torch
from transformers import BertTokenizer, BertModel

# Load model and BERT
model = joblib.load("xgb_model.pkl")
tokenizer = BertTokenizer.from_pretrained("bert_tokenizer")
bert_model = BertModel.from_pretrained("bert_model")
bert_model.eval()

# Predict function
def predict_review(text):
    if not text.strip():
        return "⚠️ Please enter a review."
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = bert_model(**inputs)
    emb = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    pred = model.predict([emb])[0]
    return "🟥 FAKE Review ❌" if pred == 0 else "🟩 REAL Review ✅"

# GUI setup
def submit_review():
    review_text = entry.get("1.0", tk.END)
    result = predict_review(review_text)
    messagebox.showinfo("Prediction", result)

root = tk.Tk()
root.title("Fake Review Detector")

label = tk.Label(root, text="Enter a review:")
label.pack(pady=10)

entry = tk.Text(root, height=5, width=50)
entry.pack()

submit_btn = tk.Button(root, text="Detect Review", command=submit_review)
submit_btn.pack(pady=10)

root.mainloop()
