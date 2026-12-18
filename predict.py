import joblib

model = joblib.load("models/improved_drug_safety_model.pkl")
vectorizer = joblib.load("models/improved_tfidf_vectorizer.pkl")

while True:
    new_text = input("enter a medical sentence(press'quit' to stop):")
    if new_text.lower() == "quit":
        print("exited")
        break


    new_text_vector = vectorizer.transform([new_text])

    prediction = model.predict(new_text_vector)

    probabilities = model.predict_proba(new_text_vector)

    print(f"not releated probability: {probabilities[0][0]:.2%}")
    print(f"releated: {probabilities[0][1]:.2%}")

    if prediction[0] == 0:
        prediction_label = "not releated" 
    else:
        prediction_label = "releated"

    print("prediction:", prediction_label)