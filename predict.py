"""
predict.py
----------
A tiny script to test the trained model from the command line.

Usage:
    python predict.py "The team won the match after a great final goal."
"""

import sys
import joblib
import os

model_path = os.path.join("model", "classifier.pkl")
vectorizer_path = os.path.join("model", "vectorizer.pkl")

if not os.path.exists(model_path):
    print("No trained model found. Please run: python train_model.py first")
    sys.exit(1)

model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

if len(sys.argv) > 1:
    text = " ".join(sys.argv[1:])
else:
    text = input("Type a sentence or short document to classify: ")

text_vector = vectorizer.transform([text])
prediction = model.predict(text_vector)[0]
probabilities = model.predict_proba(text_vector)[0]

print("\nDocument:", text)
print("Predicted category:", prediction)
print("\nConfidence per category:")
for category, prob in zip(model.classes_, probabilities):
    print(f"  {category:12s}: {prob * 100:.1f}%")
