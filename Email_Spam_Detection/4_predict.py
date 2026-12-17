import pickle
from preprocess import preprocess

# Load
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

def predict_email(text):
    text = preprocess(text)
    vector = vectorizer.transform([text])
    prediction = model.predict(vector)
    return "Spam" if prediction[0] == 1 else "Not Spam"

# Test
print(predict_email("You won a free ticket!"))