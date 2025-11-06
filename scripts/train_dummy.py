import pandas as pd
from import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score
import json
import os

def load_data(data_dir: str):
    train = pd.read_csv(os.path.join(data_dir, 'train.csv'))
    dev = pd.read_csv(os.path.join(data_dir, 'dev.csv'))
    test = pd.read_csv(os.path.join(data_dir, 'test.csv'))
    return train, dev, test

def main():
    data_dir = 'data'
    train, dev, test = load_data(data_dir)
    X_train, y_train = train['text'], train['label_id']
    X_dev, y_dev = dev['text'], dev['label_id']
    X_test, y_test = test['text'], test['label_id']

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('clf', LogisticRegression(max_iter=1000))
    ])

    pipeline.fit(X_train, y_train)

    for split_name, X, y in [('dev', X_dev, y_dev), ('test', X_test, y_test)]:
        preds = pipeline.predict(X)
        acc = accuracy_score(y, preds)
        f1 = f1_score(y, preds, average='macro')
        print(f"{split_name} accuracy: {acc:.4f}")
        print(f"{split_name} macro F1: {f1:.4f}\n")

if __name__ == '__main__':
    main()
