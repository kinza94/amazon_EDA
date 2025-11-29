# src/return_model_improved.py
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import roc_auc_score, classification_report
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/amazon_with_features.csv"
OUT = ROOT / "reports"
OUT.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(DATA)
    # pick features
    features = ['price','discount_percent','quantity','delivery_days','review_rating']
    X = df[features].fillna(0)
    if 'is_returned' not in df.columns:
        print("No target column is_returned")
        return
    y = df['is_returned'].astype(int).fillna(0)
    # train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:,1]
    preds = clf.predict(X_test)
    auc = roc_auc_score(y_test, probs)
    print("ROC AUC:", auc)
    print(classification_report(y_test, preds))
    # feature importance
    imp = pd.DataFrame({'feature':features, 'importance':clf.feature_importances_}).sort_values('importance', ascending=False)
    imp.to_csv(OUT / "return_model_importance.csv", index=False)
    print("Saved return_model_importance.csv")

if __name__ == "__main__":
    main()
