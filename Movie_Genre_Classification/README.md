# Movie Genre Classification using Machine Learning

## 📌 Project Overview

This project predicts the genre of a movie based on its title and plot description using Natural Language Processing (NLP) and Machine Learning techniques.

The project converts textual movie information into numerical features using TF-IDF Vectorization and predicts the movie genre using Logistic Regression.

---

## 📂 Dataset

Dataset Used:

IMDb Genre Classification Dataset

The dataset contains:

- 54,214 training movies
- 54,200 testing movies
- 27 movie genres

Files used:

- train_data.txt
- test_data.txt
- test_data_solution.txt

---

## 🛠 Technologies Used

- Python
- Pandas
- Scikit-learn
- Joblib

---

## 🤖 Machine Learning Algorithm

- TF-IDF Vectorization
- Logistic Regression

---

## 📁 Project Structure

```
Movie_Genre_Classification/
│
├── dataset/
│   ├── train_data.txt
│   ├── test_data.txt
│   ├── test_data_solution.txt
│   └── description.txt
│
├── model/
│   ├── genre_model.pkl
│   └── vectorizer.pkl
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

**59.33%**

The model also provides:

- Classification Report
- Confusion Matrix

---

## 💬 Example

Input:

**Title**

```
Interstellar
```

**Description**

```
Astronauts travel through a wormhole in search of a new home for humanity.
```

Output (example):

```
Predicted Genre : Sci-Fi
```

> Note: Predictions for custom movie descriptions may vary depending on the vocabulary learned from the training dataset.

---

## 🚀 Future Improvements

- Text preprocessing (stemming/lemmatization)
- Hyperparameter tuning
- Linear Support Vector Machine (LinearSVC)
- Deep Learning using LSTM or BERT
- Web deployment using Flask or Streamlit

---

## 👨‍💻 Author

Lagan Chauhan