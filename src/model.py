# src/model.py
import pandas as pd
from data_utils import load_raw, basic_clean
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report

def prepare_data(df):
    # basic features - adjust based on available columns
    features = []
    if 'price' in df.columns:
        features.append('price')
    if 'discount_percent' in df.columns:
        features.append('discount_percent')
    if 'quantity' in df.columns:
        features.append('quantity')
    if 'delivery_days' in df.columns:
        features.append('delivery_days')
    if 'review_rating' in df.columns:
        features.append('review_rating')

    # target column - try common names
    target = None
    for t in ['is_returned','returned','is_return']:
        if t in df.columns:
            target = t
            break
    if target is None:
        print("No return column found (is_returned). Model cannot run without target.")
        return None, None

    X = df[features].fillna(0)
    y = df[target].astype(int).fillna(0)
    return X, y

def main():
    df = load_raw()
    df = basic_clean(df)
    X, y = prepare_data(df)
    if X is None:
        return
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict_proba(X_test)[:,1]
    print("ROC AUC:", roc_auc_score(y_test, preds))
    print("Classification report (threshold 0.5):")
    print(classification_report(y_test, preds>0.5))

if __name__ == "__main__":
    main()
