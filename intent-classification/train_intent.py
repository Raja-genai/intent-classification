#!/usr/bin/env python3
"""train_intent.py
Train a TF-IDF + Logistic Regression intent classifier and save the pipeline.
"""
import argparse
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import os

def main(args):
    df = pd.read_csv(args.data)
    X = df['text']
    y = df['intent']
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe = make_pipeline(
        TfidfVectorizer(ngram_range=(1,2), max_features=5000),
        LogisticRegression(max_iter=1000, solver='liblinear')
    )
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_val)
    print(classification_report(y_val, preds))
    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    joblib.dump(pipe, args.model_out)
    print(f"Saved model to {args.model_out}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--model_out', default='models/intent_model.joblib')
    args = parser.parse_args()
    main(args)
