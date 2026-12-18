from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import joblib
import json

train_texts = []
train_labels = []
with open("data/train.jsonl", "r", encoding= "utf-8") as file:
    for line in file:
        record = json.loads(line)

        train_texts.append(record["text"])
        train_labels.append(record["label"])

print("training texts:", len(train_texts))
print("training labels:", len(train_labels))
print("first one of trained texts:", train_texts[0])
print("first of trained labels", train_labels[0])
print("5th of texts", train_texts[4])
print("5th of labels", train_labels[4])


test_texts = []
test_labels = []

with open("data/test.jsonl", "r", encoding= "utf-8") as file:
    for line in file:
        record = json.loads(line)

        test_texts.append(record["text"])
        test_labels.append(record["label"])

print("test texts:", len(test_texts))
print("test labels:", len(test_labels))
print("1st test texts:", test_texts[0])
print("1st test labels:", test_labels[0])

vectorizer = TfidfVectorizer()
train_vectors = vectorizer.fit_transform(train_texts)
test_vectors = vectorizer.transform(test_texts)
model = LogisticRegression(max_iter=1000)
model.fit(train_vectors, train_labels)
joblib.dump(model, "drug_safety_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
print("model and vectorizer saved.")
predictions = model.predict(test_vectors)

print(classification_report(test_labels, predictions))
mistakes = 0
for i in range(len(test_labels)):
    if test_labels[i] != predictions[i]:
        print("\n text:", test_texts[i])
        print("actual labels:", test_labels[i])
        print("predicted label:", predictions[i])

        mistakes += 1
        if mistakes == 5:
         break

new_text = input("add the new data from user:")
new_text_vector = vectorizer.transform([new_text])
prediction = model.predict(new_text_vector)

print("predicted output:", prediction[0])

probabilities = model.predict_proba(new_text_vector)
print("first predicition:", probabilities[0][0])
print("second predicitions:", probabilities[0][1])

prediction = model.predict(new_text_vector)
if prediction[0] == 0:
    predicted_label = "not related"
else:
    predicted_label = "related"

print("predicted_label:", predicted_label)

print(classification_report(test_labels, predictions))

matrix = confusion_matrix(test_labels, predictions)
print("matrix: ", matrix)
false_negatives = 0
for i in range(len(test_labels)):
    if test_labels[i] == 1 and predictions[i] == 0:
        print("text :", test_texts[i])
        print("test labels", test_labels[i])
        print("predicted labels: ", predictions[i])


        false_negatives += 1
        if false_negatives == 10:
            break