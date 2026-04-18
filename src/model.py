from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import pickle
import os

class MovieGenreClassifier:
    def __init__(self, max_features=5000, random_state=42):
        self.vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english')
        self.classifier = LogisticRegression(max_iter=1000, n_jobs=-1, random_state=random_state)
        
    def train(self, X_train, y_train):
        print("Vectorizing text data...")
        X_train_vectorized = self.vectorizer.fit_transform(X_train)
        
        print("Training Logistic Regression model...")
        self.classifier.fit(X_train_vectorized, y_train)
        print("Training complete.")
        
    def evaluate(self, X_test, y_test):
        print("Vectorizing test data...")
        X_test_vectorized = self.vectorizer.transform(X_test)
        
        print("Generating predictions...")
        predictions = self.classifier.predict(X_test_vectorized)
        
        acc = accuracy_score(y_test, predictions)
        print(f"Accuracy: {acc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, predictions))
        return acc, predictions
        
    def predict(self, X_new):
        X_vectorized = self.vectorizer.transform(X_new)
        return self.classifier.predict(X_vectorized)
        
    def save(self, directory='model', filename='movie_genre_classifier.pkl'):
        os.makedirs(directory, exist_ok=True)
        filepath = os.path.join(directory, filename)
        with open(filepath, 'wb') as f:
            pickle.dump((self.vectorizer, self.classifier), f)
            print(f"Model saved to {filepath}")
            
    def load(self, filepath='model/movie_genre_classifier.pkl'):
        with open(filepath, 'rb') as f:
            self.vectorizer, self.classifier = pickle.load(f)
            print(f"Model loaded from {filepath}")
