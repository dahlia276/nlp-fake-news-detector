import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os
import time
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    def __init__(self, model_type='logistic_regression', random_state=42):
          self.model_type = model_type
          self.random_state = random_state
          self.model = None
          self.best_params = None
          self.training_time = None
          
    def create_model(self, **Kwargs):
        if self.model_type == 'logistic_regression':
            self.model = LogisticRegression(
                max_iter=1000,
                random_state=self.random_state,
                class_weight='balanced',
                **Kwargs # to support new unspecified params
            )
        elif self.model_type == 'naive_bayes':
            self.model = MultinomialNB(**kwargs)
        elif self.model_type == 'svm':
            self.model = LinearSVC(
                max_iter=2000,
                random_state=self.random_state,
                class_weight='balanced',
                dual=False, # since we have more samples than features (faster, less memory)
                **Kwargs
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        return self.model
    
    def train(self, X_train, y_train):
        if self.model is None:
            self.create_model()
        print(f"Training {self.model_type}...")
        start_time = time.time()
        self.model.fit(X_train, y_train)
        self.training_time = time.time() - start_time
        print(f"Training complete in {self.training_time:.2f} seconds")
        return self.model
    
    def predict(self, X):
        return self.model.predict(X)
    
    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=['True News', 'Fake News'])
        cm = confusion_matrix(y_test, y_pred)
        print(f"Evaluation Results:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Classification Report: {report}")
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': y_pred
        }
        
    def hyperparameter_tuning(self, X_train, y_train, param_grid=None, cv=5):
        if param_grid is None:
            if self.model_type == 'logistic_regression':
                param_grid = {
                    'C': [0.01, 0.1, 1.0, 10.0],
                    'penalty': ['l2'],
                    'solver': ['liblinear', 'lbfgs']
                }
            elif self.model_type == 'naive_bayes':
                param_grid = {
                    'alpha': [0.01, 0.1, 0.5, 1.0]
                }
            elif self.model_type == 'svm':
                param_grid = {
                    'C': [0.01, 0.1, 1.0, 10.0],
                    'loss': ['hinge', 'squared_hinge']
                }
                
        print(f"Hyperparameter tuning for {self.model_type}...")
        print(f"Parameter grid: {param_grid}")
        
        grid_search = GridSearchCV(
            self.model,
            param_grid,
            cv=cv,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        start_time = time.time()
        grid_search.fit(X_train, y_train)
        tuning_time = time.time() - start_time
        self.model = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        
        print(f"Hyperparameter tuning complete in {tuning_time:.2f} seconds!")
        print(f"Best parameters: {self.best_params}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        
        return self.model
    
    def save_model(self, path='models/model.pkl'):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                        'model': self.model,
                'model_type': self.model_type,
                'best_params': self.best_params,
                'training_time': self.training_time
            }, f)
        print(f"Model saved to: {path}")
        
        
    def load_model(self, path='models/model.pkl'):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.model = data['model']
        self.model_type = data.get('model_type', self.model_type)
        self.best_params = data.get('best_params')
        print(f"Model loaded from: {path}")
        return self.model
    
def main():
        # Test model trainer with dummy data
        X = np.random.rand(100, 10)
        y = np.random.randint(0, 2, 100)
        
        trainer = ModelTrainer('logistic_regression')
        trainer.create_model()
        trainer.train(X, y)
        print(f"{trainer.model_type} works!")
        
        trainer = ModelTrainer('svm')
        trainer.create_model()
        trainer.train(X, y)
        print(f"{trainer.model_type} works!")
        print("Model trainer test complete!")
        
if __name__ == "__main__":
    main()
        