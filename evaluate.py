import json
import joblib

from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

model = joblib.load("drug_safety_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

texts = []
expected_labels = []

with open("data/test.jsonl", "r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)
        texts.append(record["text"])
        expected_labels.append(record["label"])        
text_vectors = vectorizer.transform(texts)
predictions = model.predict(text_vectors)
precision = precision_score(expected_labels, predictions)
recall = recall_score(expected_labels, predictions)
f1 = f1_score(expected_labels, predictions)
confusion__matrix = confusion_matrix(expected_labels, predictions)
correct_count = 0
errors = []
for i in range(len(expected_labels)):
    if expected_labels[i] != predictions[i]:
        errors.append({"text": texts[i], "actual": expected_labels[i], "predicted": predictions[i]})
print("total incorrect predictions:", len(errors))
print("first 10 errors:")

for error in errors[:10]:
    print("text:", error["text"])
    print("acutal:", error["actual"])
    print("predicted:", error["predicted"])
for text, expected, predicted in zip(texts, expected_labels, predictions):
    print("sentences:", text )
    print("expected:", expected)
    print("predicted:", predicted)
    print("correct:", expected == predicted)
    if expected == predicted:
        correct_count += 1
    print()
total = len(expected_labels)
accuracy = (correct_count/total) * 100

print("total examples:", total)
print("correct predictions:", correct_count)
print("accuracy:",accuracy, "%" )
print("incorrect predictions:", total - correct_count)
print("precision:", precision)
print("recall:", recall)
print("f1 score:", f1)
print("confusion matrix:", confusion__matrix)