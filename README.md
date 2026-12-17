# Spamurai

[![Cover](https://img.shields.io/badge/Visual-Cover-blue)](assets/cover%20image.jpg)
[![Pipeline](https://img.shields.io/badge/Architecture-NLP_Pipeline-purple)](assets/pipeline.jpg)
[![Demo](https://img.shields.io/badge/UI-Streamlit_Demo-green)](assets/dashboard.jpg)
[![License](https://img.shields.io/badge/License-MIT-orange)](LICENSE)

**Slices through junk texts before they hit your inbox.**

![Spamurai Banner](assets/cover%20image.jpg)

An end-to-end NLP and machine learning web app that classifies incoming SMS messages as **Spam** or **Ham** (legitimate) in real time using **NLTK text preprocessing**, **TF-IDF vectorization**, and a **Multinomial Naive Bayes** classifier served via **Streamlit**.

---

## System Architecture & NLP Pipeline

![Spamurai System Architecture](assets/pipeline.jpg)

1. **Data & Cleaning (`spam.csv`):** Loads labeled SMS messages, removes unused columns and duplicates, and encodes labels (`0` = Ham, `1` = Spam).
2. **NLTK Text Preprocessing:** Lowercases text, tokenizes words (`nltk.word_tokenize`), filters alphanumeric tokens, removes English stopwords, and applies Porter stemming (`PorterStemmer`).
3. **Feature Extraction (`vectorizer.pkl`):** Transforms stemmed tokens into a 3,000-feature TF-IDF matrix (`TfidfVectorizer(max_features=3000)`).
4. **Classification (`model.pkl`):** Trains a `MultinomialNB` classifier on an 80/20 train-test split, evaluated on accuracy and precision.
5. **Live Inference (`app.py`):** Loads the serialized vectorizer and model into a Streamlit interface for instant message classification.

---

## Live Demo Preview

![Spamurai Streamlit Demo](assets/dashboard.jpg)

---

## Project Structure

```text
Spamurai/
├── assets/                  # Banner, architecture pipeline, and UI preview visuals
├── .gitignore               # Ignored cache and local artifacts
├── LICENSE                  # MIT License
├── README.md                # Project documentation and setup guide
├── app.py                   # Interactive Streamlit web app for live SMS testing
├── model.pkl                # Serialized Multinomial Naive Bayes model
├── requirements.txt         # Python dependencies
├── sms_spam_detection.py    # Initial EDA and model experimentation script
├── spam.csv                 # Labeled SMS dataset (Spam vs. Ham)
├── spam_detfinal.py         # End-to-end preprocessing, training, and evaluation pipeline
└── vectorizer.pkl           # Fitted TF-IDF vectorizer (max_features=3000)
```

---

## Quick Start

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ruthcore-cloud/Spamurai.git
   cd Spamurai
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download required NLTK tokenizers/stopwords (first run only):**
   ```bash
   python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
   ```

4. **Launch the Streamlit web app:**
   ```bash
   streamlit run app.py
   ```
   *(Optional)* Retrain `model.pkl` and `vectorizer.pkl` from `spam.csv`:
   ```bash
   python spam_detfinal.py
   ```

---

## License

This project is licensed under the [MIT License](LICENSE).
