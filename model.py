import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def clean_text(text):
    """
    Cleans raw news text by converting it to lowercase and removing non-alphabetic characters.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text

def load_and_preprocess_data(true_csv_path, fake_csv_path):
    """
    Loads True.csv and Fake.csv, labels them, combines, and shuffles the dataset.
    """
    true_df = pd.read_csv(true_csv_path)
    fake_df = pd.read_csv(fake_csv_path)
    
    true_df["label"] = 1  # True news
    fake_df["label"] = 0  # Fake news
    
    df = pd.concat([true_df, fake_df], axis=0)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Concatenate title and text for better features
    df["text"] = df["title"].fillna("") + " " + df["text"].fillna("")
    df["text"] = df["text"].apply(clean_text)
    
    return df

def train_and_evaluate_models(df):
    """
    Splits the data, vectorizes text using TF-IDF, trains baseline ML models,
    and returns models, vectorizer, and evaluation metrics.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42
    )
    
    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    models = {}
    metrics = {}
    
    # 1. Logistic Regression
    lr = LogisticRegression(max_iter=200, random_state=42)
    lr.fit(X_train_tfidf, y_train)
    lr_pred = lr.predict(X_test_tfidf)
    lr_acc = accuracy_score(y_test, lr_pred)
    lr_p, lr_r, lr_f1, _ = precision_recall_fscore_support(y_test, lr_pred, average="binary")
    
    models["Logistic Regression"] = lr
    metrics["Logistic Regression"] = {
        "Accuracy": lr_acc,
        "Precision": lr_p,
        "Recall": lr_r,
        "F1-Score": lr_f1
    }
    
    # 2. Decision Tree
    dt = DecisionTreeClassifier(max_depth=50, random_state=42)
    dt.fit(X_train_tfidf, y_train)
    dt_pred = dt.predict(X_test_tfidf)
    dt_acc = accuracy_score(y_test, dt_pred)
    dt_p, dt_r, dt_f1, _ = precision_recall_fscore_support(y_test, dt_pred, average="binary")
    
    models["Decision Tree"] = dt
    metrics["Decision Tree"] = {
        "Accuracy": dt_acc,
        "Precision": dt_p,
        "Recall": dt_r,
        "F1-Score": dt_f1
    }
    
    # 3. Random Forest (limit n_estimators for speed/memory efficiency in app)
    rf = RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=42)
    rf.fit(X_train_tfidf, y_train)
    rf_pred = rf.predict(X_test_tfidf)
    rf_acc = accuracy_score(y_test, rf_pred)
    rf_p, rf_r, rf_f1, _ = precision_recall_fscore_support(y_test, rf_pred, average="binary")
    
    models["Random Forest"] = rf
    metrics["Random Forest"] = {
        "Accuracy": rf_acc,
        "Precision": rf_p,
        "Recall": rf_r,
        "F1-Score": rf_f1
    }
    
    return vectorizer, models, metrics

def predict_ml(news_text, vectorizer, model):
    """
    Predicts the credibility of a news article using a trained Scikit-learn model.
    """
    cleaned = clean_text(news_text)
    tfidf_text = vectorizer.transform([cleaned])
    pred = model.predict(tfidf_text)[0]
    prob = model.predict_proba(tfidf_text)[0] if hasattr(model, "predict_proba") else None
    
    confidence = prob[pred] if prob is not None else 1.0
    label = "True News" if pred == 1 else "Fake News"
    
    return label, confidence

def predict_transformer(news_text):
    """
    Predicts credibility using a pretrained Hugging Face Transformer pipeline.
    Falls back gracefully if libraries are missing.
    """
    try:
        from transformers import pipeline
        # Use a model specifically fine-tuned for fake news detection
        classifier = pipeline("text-classification", model="mrm8488/bert-tiny-finetuned-fake-news-detection")
        
        # Limit text length to avoid token limit errors in BERT (512 tokens)
        truncated_text = news_text[:1000]
        result = classifier(truncated_text)[0]
        
        label_map = {
            "LABEL_0": "Fake News",
            "LABEL_1": "True News",
            "fake": "Fake News",
            "real": "True News"
        }
        
        raw_label = result["label"].lower()
        confidence = result["score"]
        
        # Determine the mapped label
        if "fake" in raw_label or "0" in raw_label:
            label = "Fake News"
        else:
            label = "True News"
            
        return label, confidence, "Hugging Face (BERT)"
    except ImportError:
        raise ImportError("Hugging Face 'transformers' or 'torch' libraries are not installed.")
    except Exception as e:
        raise RuntimeError(f"Transformer model error: {str(e)}")
