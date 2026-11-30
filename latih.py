import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from fitur import buat_preprocessor, tambah_fitur

def main():
    df = pd.read_csv('kasus03_penguins.csv').dropna(subset=['species'])
    X = df.drop(columns=['species'])
    y = df['species']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    kandidat_model = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'KNN (k=5)': KNeighborsClassifier(n_neighbors=5),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    best_model_name = None
    best_pipeline = None
    best_f1 = -1.0
    
    print("=== PERBANDINGAN MODEL ===")
    for nama, clf in kandidat_model.items():
        pipe = Pipeline([
            ('feature_eng', FunctionTransformer(tambah_fitur)),
            ('preprocessor', buat_preprocessor()),
            ('classifier', clf)
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='macro')
        print(f"{nama:20s} | Accuracy: {acc*100:.2f}% | Macro F1: {f1:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = nama
            best_pipeline = pipe
            best_pred = y_pred

    print(f"\n=== MODEL TERBAIK: {best_model_name} ===")
    print(classification_report(y_test, best_pred))
    
    os.makedirs('models', exist_ok=True)
    output_path = 'models/model_penguin.joblib'
    joblib.dump(best_pipeline, output_path)
    print(f"Model berhasil disimpan ke: {output_path}")

if __name__ == '__main__':
    main()