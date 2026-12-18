import os
import joblib


import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

def loads_jsonl(path):
    texts, labels = [],[]
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            texts.append(record["text"])
            labels.append(record["label"])
    return texts, labels

train_texts, train_labels = loads_jsonl("data/train.jsonl")
test_texts, test_labels = loads_jsonl("data/test.jsonl")
vectorizer = TfidfVectorizer(
    ngram_range=(1,2),
    min_df=2,
    sublinear_tf=True
)

train_vectors = vectorizer.fit_transform(train_texts)
test_vectors = vectorizer.transform(test_texts)

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    C=2.0
)
model.fit(train_vectors, train_labels)
predictions = model.predict(test_vectors)

print("confusion matrix:", confusion_matrix(test_labels, predictions))
print("classification report:", classification_report(test_labels, predictions))


os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/improved_drug_safety_model.pkl")
joblib.dump(vectorizer, "models/improved_tfidf_vectorizer.pkl")
print("all models and vectorizer was updated succesfully")