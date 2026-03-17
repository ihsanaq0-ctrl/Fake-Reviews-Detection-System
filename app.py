# train_model.py
import re
import string
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from transformers import BertTokenizer, BertModel
import torch
import nltk
nltk.download('stopwords')

# 1️⃣ Load & preprocess
df = pd.read_csv("Preprocessed Fake Reviews Detection Dataset.csv", encoding="latin-1")
df.drop(columns=["Unnamed: 0"], inplace=True, errors="ignore")
df["label"] = df["label"].map({"CG": 1, "OR": 0})
df = df[df["label"].isin([0,1])]
df.dropna(subset=["text_"], inplace=True)
df = df[df["text_"].str.strip() != ""]

# text cleaning
nltk.download('stopwords')
stop_words = set(stopwords.words("english"))
def clean_text(text):
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join(w for w in text.split() if w not in stop_words)

df["cleaned_text"] = df["text_"].apply(clean_text)

# 2️⃣ Split
X_raw = df["cleaned_text"].tolist()
y = df["label"].values
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y
)

# 3️⃣ Load BERT
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
bert = BertModel.from_pretrained("bert-base-uncased")
bert.eval()

# 4️⃣ Embed
def embed(texts):
    embs = []
    for txt in tqdm(texts, desc="Embedding"):
        inputs = tokenizer(txt, return_tensors="pt", truncation=True, padding=True, max_length=128)
        with torch.no_grad():
            out = bert(**inputs)
        embs.append(out.last_hidden_state.mean(dim=1).squeeze().numpy())
    return np.vstack(embs)

X_train_bert = embed(X_train_raw)
X_test_bert  = embed(X_test_raw)

# 5️⃣ Balance
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train_bert, y_train)

# 6️⃣ Train
model = XGBClassifier(random_state=42, eval_metric="logloss", use_label_encoder=False)
model.fit(X_train_res, y_train_res)

# 7️⃣ Evaluate
y_pred = model.predict(X_test_bert)
y_proba = model.predict_proba(X_test_bert)[:,1]

print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))

# 8️⃣ Save artifacts
joblib.dump(model, "xgb_model.pkl")
tokenizer.save_pretrained("bert_tokenizer")
bert.save_pretrained("bert_model")
np.save("X_test_bert.npy", X_test_bert)
np.save("y_test.npy", y_test)
print("\n✅ All artifacts saved.")
