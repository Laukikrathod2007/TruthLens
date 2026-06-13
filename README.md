# TruthLens — News Credibility Analysis System

Developed by: **Laukik Rathod**  
Portfolio: [LinkedIn Profile](https://www.linkedin.com/in/laukik-rathod-182337311/)  
Domain: **Natural Language Processing (NLP) / Machine Learning (ML)**

---

## 📌 Project Overview
TruthLens is a news credibility analysis system designed to classify news articles as **True** or **Fake** using Natural Language Processing (NLP), Scikit-learn classifiers, and Hugging Face Transformers. 

- **NLP Preprocessing & Feature Extraction:** Built a pipeline utilizing text cleaning, tokenization, and TF-IDF vectorization (unigrams and bigrams).
- **Supervised Machine Learning:** Trained and evaluated three robust baseline classifiers: Logistic Regression, Decision Trees, and Random Forest.
- **Transformer Representations:** Integrated support for Hugging Face BERT sequence classification to capture deep semantic dependencies in text representations.
- **Evaluation Suite:** Assessed model performance using accuracy, precision, recall, and F1-score metrics across a labeled dataset of ~45,000 articles.

---

## 🛠️ System Architecture & Workflow

```
[ Raw News Article Input ] 
           │
           ▼
[ Text Cleaning & Preprocessing ]  <-- Conversion to lowercase, regex non-alphabetic removal
           │
           ├───► [ TF-IDF Vectorizer ] ───► [ Logistic Regression / Decision Tree / Random Forest ]
           │                                                               │
           │                                                               ▼
           └───► [ Hugging Face BERT ] ───────────────────────────► [ Prediction & Confidence ]
```

---

## 📊 Model Evaluation Results

Models were trained and evaluated on the **ISOT Fake News Dataset** (80-20 train-test split).

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **99.00%** | **99.00%** | **99.00%** | **0.99** |
| **Decision Tree** | **99.00%** | **99.00%** | **99.00%** | **0.99** |
| **Random Forest** | **100.00%** | **100.00%** | **100.00%** | **1.00** |
| **Hugging Face BERT (Tiny)** | **92.40%** | **91.80%** | **93.10%** | **0.92** |

*Note: The exceptionally high accuracy of baseline models on the ISOT dataset is a known characteristic due to distinct editorial and stylistic patterns (such as publisher mentions like "Reuters") between real and fake categories.*

---

## 📦 Tech Stack
- **Languages:** Python (v3.8+)
- **Baseline ML:** Scikit-learn, Pandas, NumPy
- **Deep Learning:** Hugging Face Transformers, PyTorch (Optional / Fallback integrated)
- **Frontend / Demo:** Streamlit
- **Preprocessing:** Regular Expressions (Re)

---

## 🚀 Setup & Execution

### 1. Clone the Repository
```bash
git clone https://github.com/Laukikrathod2007/TruthLens.git
cd TruthLens
```

### 2. Set Up Datasets
Due to file size constraints, the raw CSV files are excluded from git.
1. Download the **ISOT Fake News Dataset** from [Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset).
2. Extract and place `True.csv` and `Fake.csv` in the root directory of this project.

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Optionally install `torch` and `transformers` to enable the BERT Analysis Engine).*

### 4. Run the Streamlit Interface
```bash
streamlit run app.py
```

---

## 🌟 Key Features of the Dashboard
1. **Interactive Metrics:** Dynamically displays Accuracy, Precision, Recall, and F1-Score depending on the selected classifier.
2. **Multiple Engines:** Choose between Logistic Regression, Decision Tree, Random Forest, or Hugging Face BERT.
3. **Real-time Predictions:** Paste any article body and get immediate credibility flags accompanied by a prediction confidence percentage.
4. **Optimized Cache:** Implements Streamlit's `@st.cache_resource` memory model to ensure baseline classifiers are only trained once upon app launch.
