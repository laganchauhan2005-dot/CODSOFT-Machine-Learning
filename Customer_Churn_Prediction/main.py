import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ----------------------------
# Load Dataset
# ----------------------------
df = pd.read_csv("dataset/Churn_Modelling.csv")

# Remove unnecessary columns
df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])

# Encode categorical columns
le_gender = LabelEncoder()
le_geo = LabelEncoder()

df["Gender"] = le_gender.fit_transform(df["Gender"])
df["Geography"] = le_geo.fit_transform(df["Geography"])

# Features and Target
X = df.drop("Exited", axis=1)
y = df["Exited"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
print("=" * 50)
print("Accuracy :", accuracy_score(y_test, y_pred))
print("=" * 50)

print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix\n")
print(confusion_matrix(y_test, y_pred))

# Save everything
joblib.dump(model, "model/churn_model.pkl")
joblib.dump(le_gender, "model/gender_encoder.pkl")
joblib.dump(le_geo, "model/geography_encoder.pkl")

print("\nModel Saved Successfully!")

# -----------------------------------
# User Prediction
# -----------------------------------

print("\nTry Your Own Customer\n")

credit = int(input("Credit Score : "))

geo = input("Geography (France/Germany/Spain): ")

gender = input("Gender (Male/Female): ")

age = int(input("Age : "))

tenure = int(input("Tenure : "))

balance = float(input("Balance : "))

products = int(input("Number of Products : "))

card = int(input("Has Credit Card (1/0): "))

active = int(input("Is Active Member (1/0): "))

salary = float(input("Estimated Salary : "))

sample = pd.DataFrame({
    "CreditScore":[credit],
    "Geography":[le_geo.transform([geo])[0]],
    "Gender":[le_gender.transform([gender])[0]],
    "Age":[age],
    "Tenure":[tenure],
    "Balance":[balance],
    "NumOfProducts":[products],
    "HasCrCard":[card],
    "IsActiveMember":[active],
    "EstimatedSalary":[salary]
})

prediction = model.predict(sample)

if prediction[0] == 1:
    print("\nPrediction : Customer Will Leave (Churn)")
else:
    print("\nPrediction : Customer Will Stay")

print("\nThank you!")