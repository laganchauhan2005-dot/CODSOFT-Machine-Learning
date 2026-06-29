# Spam SMS Detection using Machine Learning

## 📌 Project Overview

This project is a Machine Learning application that classifies SMS messages as **Spam** or **Ham (Not Spam)**. The model is trained using the SMS Spam Collection dataset and predicts whether a new message is spam.

---

## 📂 Dataset

Dataset Used:
SMS Spam Collection Dataset

The dataset contains **5,572 SMS messages** labeled as:

- Ham (Not Spam)
- Spam

---

## 🛠 Technologies Used

- Python
- Pandas
- Scikit-learn
- Joblib

---

## 🤖 Machine Learning Algorithm

- TF-IDF Vectorization
- Multinomial Naive Bayes Classifier

---

## 📁 Project Structure

```
Spam_SMS_Detection/
│
├── dataset/
│   └── spam.csv
│
├── model/
│   ├── spam_model.pkl
│   └── vectorizer.pkl
│
├── main.py
├── requirements.txt
└── README.md
```

---

## ⚙ Installation

Install the required libraries:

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

**96.68%**

The model also displays:

- Classification Report
- Confusion Matrix

---

## 💬 Example

Input:

```
Congratulations!
You have won ₹10,00,000.
Click here to claim your prize.
```

Output:

```
Prediction: SPAM
```

---

## 🚀 Future Improvements

- Use Deep Learning (LSTM)
- Deploy as a Web Application using Flask
- Improve prediction on unseen messages

---

## 👨‍💻 Author

Lagan Chauhan