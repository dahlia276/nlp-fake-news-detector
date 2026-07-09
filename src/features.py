import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import pickle
import os
from typing import Tuple, Optional

class FeatureExtractor:
    def __init__(self, max_features=5000, ngram_range=(1,2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = None
        self.feature_type = None
        
    def extract_bow(self, texts, fit=True):
        vectorizer = CountVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=5, # ignoring words appearing in less than 5 docs
            max_df=0.8 # ignoring words appearing in more than 80% of docs
        )
        
        if fit:
            features = vectorizer.fit_transform(texts)
            self.vectorizer = vectorizer
            self.feature_type = 'bow'
        else:
            features = vectorizer.transform(texts)
        return features, vectorizer
    
    def extract_tfidf(self, texts, fit=True):
        vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=5,
            max_df=0.8,
            sublinear_tf=True  # similar to normalization
        )
        if fit:
            features = vectorizer.fit_transform(texts)
            self.vectorizer = vectorizer
            self.feature_type = 'tfidf'
        else:
            features = vectorizer.transform(texts)
        return features, vectorizer
    
    def extract_ngrams(self, texts, ngram_range=(1,3), fit=True):
        vectorizer = CountVectorizer(
            max_features=self.max_features,
            ngram_range=ngram_range,
            min_df=5,
            max_df=0.8
        )
        if fit:
            features = vectorizer.fit_transform(texts)
            self.vectorizer = vectorizer
            self.feature_type = f'ngrams_{ngram_range}'
        else:
            features = vectorizer.transform(texts)
        return features, vectorizer
    
    def get_top_features(self, n=20):
        feature_names = self.vectorizer.get_feature_names_out()
        idf_scores = self.vectorizer.idf_
        top_indices = np.argsort(idf_scores)[-n:][::-1]
        top_features = []
        for idx in top_indices:
            top_features.append((feature_names[idx], idf_scores[idx]))
        return top_features
        
    def save_vectorizer(self, path='models/vectorizer.pkl'):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'vectorizer': self.vectorizer,
                'feature_type': self.feature_type,
                'max_features': self.max_features,
                'ngram_range': self.ngram_range
            }, f)
        print(f"Vectorizer saved to: {path}")
        
    def load_vectorizer(self, path='models/vectorizer.pkl'):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.vectorizer = data['vectorizer']
        self.feature_type = data.get('feature_type', 'unknown')
        self.max_features = data.get('max_features', self.max_features)
        self.ngram_range = data.get('ngram_range', self.ngram_range)
        
        print(f"Vectorizer loaded from: {path}")
        print(f"Feature type: {self.feature_type}")
        print(f"Vocabulary size: {len(self.vectorizer.get_feature_names_out())}")
        return self.vectorizer

def main():
    if __name__ == "__main__":
        main()
