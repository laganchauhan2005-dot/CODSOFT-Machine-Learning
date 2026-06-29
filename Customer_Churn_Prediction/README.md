# Customer Churn Prediction using Machine Learning

## 📌 Project Overview

Customer churn prediction is the process of identifying customers who are likely to stop using a company's services. This project uses Machine Learning to predict whether a customer will leave the bank based on customer information such as credit score, geography, age, account balance, and other features.

---

## 📂 Dataset

Dataset Used:
Churn_Modelling.csv

The dataset contains **10,000 customer records** with 10 input features and one target variable (**Exited**).

Target Classes:

- 0 → Customer Stays
- 1 → Customer Leaves

---

## 🛠 Technologies Used

- Python
- Pandas
- Scikit-learn
- Joblib

---

## 🤖 Machine Learning Algorithm

- Random Forest Classifier

---

## 📁 Project Structure

```
Customer_Churn_Prediction/
│
├── dataset/
│   └── Churn_Modelling.csv
│
├── model/
│   ├── churn_model.pkl
│   ├── gender_encoder.pkl
│   └── geography_encoder.pkl
│
├── main.py
├── requirements.txt
└── README.md
```

---

## ⚙ Installation

Install required libraries:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Project

```bash
python main.py
```

---

## 📈 Model Performance

Accuracy:

**86.50%**

The model displays:

- Classification Report
- Confusion Matrix

---

## 💬 Example

Input:

```
Credit Score : 650
Geography : France
Gender : Male
Age : 40
Tenure : 5
Balance : 50000
Products : 2
Has Credit Card : 1
Is Active Member : 1
Estimated Salary : 50000
```

Output:

```
Prediction : Customer Will Stay
```

---

## 🚀 Future Improvements

- Hyperparameter tuning using GridSearchCV
- Feature engineering
- Compare multiple ML algorithms
- Deploy using Flask or Streamlit

---

## 👨‍💻 Author

Lagan Chauhan