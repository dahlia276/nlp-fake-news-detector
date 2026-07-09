import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
sys.path.append(os.path.join(os.path.dirname(__file__), 'src')) # add src to path
from data_loader import FakeNewsDataLoader
from preprocessing import TextPreprocessor
from features import FeatureExtractor
from train import ModelTrainer
import warnings
warnings.filterwarnings('ignore')


loader = FakeNewsDataLoader(data_dir='data', random_state=42)
df = loader.load_main_data('data.csv')

if df is None:
    print("Dataset not found!")
    sys.exit(1)


df = loader.create_full_text(df)
print(f"Loaded{len(df)} samples")


print("Preprocessing text...")
preprocessor = TextPreprocessor(
    remove_stopwords=True,
    lemmatize=True,
    lowercase=True
)

df['text_processed'] = df['full_text'].apply(preprocessor.preprocess)
print(f"Preprocessing complete!")
print(f"Sample:")
print(f"Original: {df['full_text'].iloc[0][:100]}...")
print(f"Processed: {df['text_processed'].iloc[0][:100]}...")


print("Splitting data...")
X = df['text_processed']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print(f"Data split complete!")
print(f"Training: {len(X_train)} samples")
print(f"Test: {len(X_test)} samples")
print("Extracting features...")

extractor = FeatureExtractor(max_features=5000, ngram_range=(1, 2))
X_train_tfidf, tfidf_vectorizer = extractor.extract_tfidf(X_train, fit=True)
extractor.vectorizer = tfidf_vectorizer
X_test_tfidf = tfidf_vectorizer.transform(X_test)

print(f"Feature extraction complete!")
print(f"Training shape: {X_train_tfidf.shape}")
print(f"Test shape: {X_test_tfidf.shape}")

# Save vectorizer
os.makedirs('models', exist_ok=True)
extractor.save_vectorizer('models/tfidf_vectorizer.pkl')

print("\n📊 Training data class distribution:")
print(y_train.value_counts())
print(f"True News: {y_train.value_counts().get(0, 0)} ({y_train.value_counts().get(0, 0)/len(y_train)*100:.1f}%)")
print(f"Fake News: {y_train.value_counts().get(1, 0)} ({y_train.value_counts().get(1, 0)/len(y_train)*100:.1f}%)")

print("Training models...")
models = [
    ('Logistic Regression', 'logistic_regression'),
    ('Naive Bayes', 'naive_bayes'),
    ('Linear SVM', 'svm')
]

results = {}
best_model = None
best_accuracy = 0

for name, model_type in models:
    trainer = ModelTrainer(model_type, random_state=42)
    trainer.create_model()
    trainer.train(X_train_tfidf, y_train)
    eval_results = trainer.evaluate(X_test_tfidf, y_test)
    results[name] = {
        'accuracy': eval_results['accuracy'],
        'classification_report': eval_results['classification_report'],
        'confusion_matrix': eval_results['confusion_matrix']
    }
    trainer.save_model(f'models/{model_type}.pkl')
    
    # track best
    if eval_results['accuracy'] > best_accuracy:
        best_accuracy = eval_results['accuracy']
        best_model = name
        best_trainer = trainer
        best_results = eval_results

print(f"Best model: {best_model} with {best_accuracy:.4f} accuracy")


print("Hyperparameter tuning for SVM...")
svm_trainer = ModelTrainer('svm', random_state=42)
svm_trainer.create_model()
param_grid = {
    'C': [0.01, 0.1, 1.0, 10.0],
    'loss': ['hinge', 'squared_hinge']
}
svm_trainer.hyperparameter_tuning(X_train_tfidf, y_train, param_grid)

# evaluate & save tuned SVM
tuned_results = svm_trainer.evaluate(X_test_tfidf, y_test)
svm_trainer.save_model('models/svm_tuned.pkl')

print(f"Tuned SVM Performance:")
print(f"Accuracy: {tuned_results['accuracy']:.4f}")

if tuned_results['accuracy'] > best_accuracy:
    best_accuracy = tuned_results['accuracy']
    best_model = 'Tuned SVM'
    best_trainer = svm_trainer
    best_results = tuned_results
    print(f"New best model!")
print(f"Best model: {best_model} with {best_accuracy:.4f} accuracy")

print("Model Comparison...")
model_names = list(results.keys()) + ['Tuned SVM']
accuracies = [results[name]['accuracy'] for name in results.keys()] + [tuned_results['accuracy']]

# Create comparison chart
plt.figure(figsize=(10, 6))
bars = plt.bar(model_names, accuracies, color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12'])
plt.title('Model Performance Comparison', fontsize=14)
plt.xlabel('Model', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.ylim(0.5, 1.0)
plt.xticks(rotation=45, ha='right')

# Add values on bars
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{acc:.4f}', ha='center', va='bottom', fontsize=10)
plt.tight_layout()
os.makedirs('outputs', exist_ok=True)
plt.savefig('outputs/model_comparison.png', dpi=150)
plt.show()

print("Confusion Matrix - Best Model")
y_pred = best_trainer.predict(X_test_tfidf)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['True News', 'Fake News'],
            yticklabels=['True News', 'Fake News'])
plt.title(f'Confusion Matrix - {best_model}', fontsize=14)
plt.xlabel('Predicted', fontsize=12)
plt.ylabel('Actual', fontsize=12)
plt.savefig(f'outputs/confusion_matrix_best_model.png', dpi=150)
plt.show()

print(f"Model Performance Comparison:")
for name in model_names:
    acc = results[name]['accuracy'] if name in results else tuned_results['accuracy']
    print(f"{name}: {acc:.4f}")

print(f"Best Model: {best_model} ({best_accuracy:.4f})")

print(f"Saved Files:")
print(f"- Vectorizer: models/tfidf_vectorizer.pkl")
print(f"- Logistic Regression: models/logistic_regression.pkl")
print(f"- Naive Bayes: models/naive_bayes.pkl")
print(f"- Linear SVM: models/svm.pkl")
print(f"- Tuned SVM: models/svm_tuned.pkl")
print(f"- Model Comparison: outputs/model_comparison.png")
print(f"- Confusion Matrix: outputs/confusion_matrix_best_model.png")
print(f"Training complete!")

# inference on validation data
val_df = loader.load_validation_data('validation_data.csv')
if val_df is not None:
    if 'label' in val_df.columns:
        val_df = val_df.drop(columns=['label'])
    val_df = loader.create_full_text(val_df)
    val_df['text_processed'] = val_df['full_text'].apply(preprocessor.preprocess)
    X_val = tfidf_vectorizer.transform(val_df['text_processed'])
    y_val_pred = best_trainer.predict(X_val)
    print(f"Prediction distribution: {pd.Series(y_val_pred).value_counts()}")

    # add predictions to dataframe
    val_df['prediction'] = y_val_pred
    val_df['prediction_label'] = val_df['prediction'].map({0: 'True News', 1: 'Fake News'})
    print("Random Sample Predictions:")
    sample_indices = np.random.choice(len(val_df), min(5, len(val_df)), replace=False)
    for i in sample_indices:
        pred = val_df.loc[i, 'prediction']
        label = 'True News' if pred == 0 else 'Fake News'
        print(f"{i+1}. {val_df.loc[i, 'full_text'][:100]}")
        print(f"Prediction: {pred} ({label})")
    
    # save predictions
    val_df.to_csv('outputs/validation_predictions.csv', index=False)
    print(f"Predictions saved to: outputs/validation_predictions.csv")
else:
    print("No validation data found.")