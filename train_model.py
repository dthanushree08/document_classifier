"""
train_model.py
----------------
This script teaches a computer program to sort documents into categories,
the same way you might sort toys by shape or color.

Steps we follow (in plain words):
1. Look at a pile of documents where each one already has a label
   (like "this toy is a red circle").
2. Turn the words in each document into numbers, because a computer
   only understands numbers, not letters.
3. Show the computer many examples so it learns which words usually
   go with which category.
4. Test the computer on documents it has NOT seen before, to check
   if it really learned, or just memorized.
5. Save what it learned to a file, so we can reuse it later without
   teaching it again from scratch.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Step 1: Load the documents and their labels from the CSV file
data_path = os.path.join("data", "sample_documents.csv")
df = pd.read_csv(data_path)

print("Loaded", len(df), "documents")
print("Categories found:", df["category"].unique())

X = df["text"]        # the documents (the "shapes and colors")
y = df["category"]    # the correct answers (the "labels")

# Step 2: Split into a training pile (to learn from) and a testing
# pile (to check the learning worked), like showing a child 8 out
# of 10 toys to learn from, then testing on the other 2.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 3: Turn words into numbers using TF-IDF.
# In simple words: it gives more "weight" to words that are important
# and unique to a document, and less weight to common words like
# "the" or "is" that appear everywhere.
vectorizer = TfidfVectorizer(stop_words="english", min_df=1)
X_train_vectors = vectorizer.fit_transform(X_train)
X_test_vectors = vectorizer.transform(X_test)

# Step 4: Train a Naive Bayes classifier.
# This is a simple, well known algorithm that is very good at
# text classification tasks like this one.
model = MultinomialNB()
model.fit(X_train_vectors, y_train)

# Step 5: Check how well it learned using the unseen test documents
predictions = model.predict(X_test_vectors)
accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy on unseen test documents: {:.2f}%".format(accuracy * 100))
print("\nDetailed report:\n")
print(classification_report(y_test, predictions))

# Step 6: Save the trained model and the vectorizer so app.py can
# use them later without retraining every time.
os.makedirs("model", exist_ok=True)
joblib.dump(model, os.path.join("model", "classifier.pkl"))
joblib.dump(vectorizer, os.path.join("model", "vectorizer.pkl"))

print("\nSaved trained model to model/classifier.pkl")
print("Saved vectorizer to model/vectorizer.pkl")
print("\nDone. You can now run: streamlit run app.py")
