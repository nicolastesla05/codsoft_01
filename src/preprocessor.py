import pandas as pd
import re

def clean_text(text):
    text = str(text).lower()
    # Remove special characters, numbers and punctuations
    text = re.sub(r'[^a-z\s]', '', text)
    # Strip whitespace
    return text.strip()

def preprocess_data(df):
    if 'DESCRIPTION' in df.columns:
        df['cleaned_text'] = df['DESCRIPTION'].apply(clean_text)
    return df
