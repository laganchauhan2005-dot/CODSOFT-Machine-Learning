import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------------
# Load Training Data
# -----------------------------
train_df = pd.read_csv(
    "dataset/train_data.txt",
    sep=" ::: ",
    engine="python",
    names=["ID", "Title", "Genre", "Description"]
)

# -----------------------------
# Load Test Data
# -----------------------------
test_df = pd.read_csv(
    "dataset/test_data.txt",
    sep=" ::: ",
    engine="python",
    names=["ID", "Title", "Description"]
)

# -----------------------------
# Load Test Labels
# -----------------------------
solution_df = pd.read_csv(
    "dataset/test_data_solution.txt",
    sep=" ::: ",
    engine="python",
    names=["ID", "Title", "Genre", "Description"]
)

# -----------------------------
# Combine title and description
# -----------------------------
train_text = train_df["Title"] + " " + train_df["Description"]
test_text = test_df["Title"] + " " + test_df["Description"]

y_train = train_df["Genre"]
y_test = solution_df["Genre"]

# -----------------------------
# TF-IDF
# -----------------------------
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=50000
)

X_train = vectorizer.fit_transform(train_text)
X_test = vectorizer.transform(test_text)

# -----------------------------
# Logistic Regression
# -----------------------------
model = LogisticRegression(
    max_iter=1000,
    n_jobs=-1
)

model.fit(X_train, y_train)

# -----------------------------
# Prediction
# -----------------------------
predictions = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
accuracy = accuracy_score(y_test, predictions)

print("=" * 60)
print("Accuracy :", round(accuracy * 100, 2), "%")
print("=" * 60)

print("\nClassification Report\n")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix\n")
print(confusion_matrix(y_test, predictions))

# -----------------------------
# Save Model
# -----------------------------
joblib.dump(model, "model/genre_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("\nModel Saved Successfully!")

# -----------------------------
# Interactive Prediction
# -----------------------------
print("\nMovie Genre Prediction")
print("-" * 60)

while True:

    title = input("\nMovie Title (type exit to quit): ")

    if title.lower() == "exit":
        break

    description = input("Movie Description: ")

    text = title + " " + description

    text_vector = vectorizer.transform([text])

    prediction = model.predict(text_vector)

    print("\nPredicted Genre :", prediction[0])