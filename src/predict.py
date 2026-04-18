import pandas as pd
from pathlib import Path
from src.data_loader import load_data
from src.preprocessor import preprocess_data
from src.model import MovieGenreClassifier


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = BASE_DIR / 'Genre Classification Dataset'

def predict_test_data(model_path, data_path, output_path):
    print("Loading model...")
    model = MovieGenreClassifier()
    model.load(model_path)
    
    print("Loading test dataset...")
    test_df = load_data(data_path, is_test=True)
    
    if test_df.empty:
        print("Test dataset is empty or couldn't be loaded.")
        return
        
    print("Preprocessing test data...")
    test_df = preprocess_data(test_df)
    
    print("Predicting genres...")
    predictions = model.predict(test_df['cleaned_text'])
    test_df['PREDICTED_GENRE'] = predictions
    
    print(f"Saving predictions to {output_path}...")
    output_df = test_df[['ID', 'TITLE', 'PREDICTED_GENRE', 'DESCRIPTION']]
    
    # Save with custom separator ' ::: '
    with open(output_path, 'w') as f:
        for _, row in output_df.iterrows():
            f.write(f"{row['ID']} ::: {row['TITLE']} ::: {row['PREDICTED_GENRE']} ::: {row['DESCRIPTION']}\n")
            
    print("Done!")

if __name__ == '__main__':
    predict_test_data(
        model_path=str(BASE_DIR / 'model' / 'movie_genre_classifier.pkl'),
        data_path=str(DEFAULT_DATA_DIR / 'test_data.txt'),
        output_path=str(BASE_DIR / 'predictions.txt')
    )
