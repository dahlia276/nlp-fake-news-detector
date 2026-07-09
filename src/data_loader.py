import pandas as pd
import numpy as np
import os
from typing import Tuple, Optional
from sklearn.model_selection import train_test_split

class FakeNewsDataLoader:
    
    def __init__(self, data_dir='data', random_state=42):
        self.data_dir = data_dir
        self.df = None
        self.validation_df = None
        self.random_state = random_state
        
    def load_main_data(self, filename = 'data.csv') -> pd.DataFrame:
        file_path = os.path.join(self.data_dir, filename)
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            return None
        
        print(f"Loading main dataset from: {file_path}")
        self.df = pd.read_csv(file_path)
        
        print(f"Main dataset loaded successfully!")
        print(f"Total samples: {len(self.df)}")
        print(f"Columns: {self.df.columns.tolist()}")
        return self.df
    
    def load_validation_data(self, filename='validation_data.csv') -> pd.DataFrame:
        file_path = os.path.join(self.data_dir, filename)
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            return None
        
        print(f"Loading inference dataset from: {file_path}")
        self.validation_df = pd.read_csv(file_path)
        
        if self.validation_df is not None:
            print(f"inference dataset loaded successfully!")
            print(f"Total samples: {len(self.validation_df)}")
            print(f"Columns: {self.validation_df.columns.tolist()}")
        else:
            print("Validation data could not be loaded.")
    
        return self.validation_df
    
    def create_full_text(self, df=None):
        title_col = 'title' if 'title' in df.columns else None
        text_col = 'text' if 'text' in df.columns else None
        
        if title_col and text_col:
            df['full_text'] = df[title_col].fillna('') + ' ' + df[text_col].fillna('')
        elif text_col:
            df['full_text'] = df[text_col].fillna('')
        elif title_col:
            df['full_text'] = df[title_col].fillna('')
        else:
            # If no title or text, use the first string column
            string_cols = df.select_dtypes(include=['object']).columns
            if len(string_cols) > 0:
                df['full_text'] = df[string_cols[0]].fillna('')
                print(f"Using column '{string_cols[0]}' as text")
            else:
                print("No text column found!")
                return df
        
        print("Created 'full_text' column")
        return df
    
    def split_data(self, df=None, test_size=0.2, val_size=0.1):
        if df is None:
            df = self.df
        label_col = 'label' if 'label' in df.columns else df.columns[-1]
        print(f"Using '{label_col}' as label column")
        
        X = df['full_text'] if 'full_text' in df.columns else df.iloc[:, 0]
        y = df[label_col]
        
        train_val_size = 1 - test_size
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y,
            test_size=test_size,
            stratify=y,
            random_state=self.random_state
        )
        
        val_ratio = val_size / train_val_size
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val,
            test_size=val_ratio,
            stratify=y_train_val,
            random_state=self.random_state
        )
        
        print(f"Data Split Summary:")
        print(f"Training: {len(X_train)} samples ({len(X_train)/len(df)*100:.1f}%)")
        print(f"Validation: {len(X_val)} samples ({len(X_val)/len(df)*100:.1f}%)")
        print(f"Test: {len(X_test)} samples ({len(X_test)/len(df)*100:.1f}%)")
        print(f"Training class distribution: {y_train.value_counts().to_dict()}")
        print(f"Validation class distribution: {y_val.value_counts().to_dict()}")
        print(f"Test class distribution: {y_test.value_counts().to_dict()}")
        return X_train, X_val, X_test, y_train, y_val, y_test


    def get_validation_data(self):
        if self.validation_df is None:
            print("Validation data not loaded.")
            return None

        if 'full_text' not in self.validation_df.columns:
            self.validation_df = self.create_full_text(self.validation_df)
        return self.validation_df
    
    
    def get_class_distribution(self, df=None):
            if df is None:
                df = self.df
                label_col = 'label' if 'label' in df.columns else df.columns[-1]
                return df[label_col].value_counts()
            
def main(): # Load main data
    loader = FakeNewsDataLoader(data_dir='data')
    df = loader.load_main_data('data.csv')
    if df is not None:
        df = loader.create_full_text(df)
        print(f"Loaded {len(df)} samples")
    X_train, X_val, X_test, y_train, y_val, y_test = loader.split_data()
    val_df = loader.load_validation_data('validation_data.csv')
    if val_df is not None:
        val_df = loader.create_full_text(val_df)
        print(f"Validation data: {len(val_df)} samples")
print("Data loader test complete!")

if __name__ == "__main__":
    main()
        