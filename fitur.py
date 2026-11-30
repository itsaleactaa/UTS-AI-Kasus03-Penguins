import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

KOLOM_NUMERIK = [
    'bill_length_mm',
    'bill_depth_mm',
    'flipper_length_mm',
    'body_mass_g',
    'bill_ratio'
]
KOLOM_KATEGORIKAL = ['island', 'sex']

def tambah_fitur(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    if 'sex' in data.columns:
        data['sex'] = data['sex'].replace('.', np.nan)
    
    # Membuat fitur rasio panjang dan kedalaman paruh
    data['bill_ratio'] = data['bill_length_mm'] / data['bill_depth_mm']
    
    # Menghapus kolom year
    data = data.drop(columns=['year'], errors='ignore')
    return data

def buat_preprocessor() -> ColumnTransformer:
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])
    return ColumnTransformer([
        ('num', num_pipeline, KOLOM_NUMERIK),
        ('cat', cat_pipeline, KOLOM_KATEGORIKAL)
    ])