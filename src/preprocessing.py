import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import warnings
warnings.filterwarnings('ignore')

try:
    nltk.data.find('tokenizers/punkt')
except:
    print("Downloading NLTK data...")
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('omw-1.4')
    print("NLTK data downloaded!")

class TextPreprocessor:
    def __init__(self, remove_stopwords=True, lemmatize=True, lowercase=True):
           self.remove_stopwords = remove_stopwords
           self.lemmatize = lemmatize
           self.lowercase = lowercase
           self.stopwords = set(stopwords.words('english'))
           self.stopwords.update([
            'said', 'says', 'say', 'would', 'could', 'one', 'two', 'three',
            'also', 'even', 'make', 'may', 'see', 'go', 'get', 'use', 'new',
            'year', 'people', 'time', 'way', 'like', 'know', 'good', 'well'
        ])
           self.lemmatizer = WordNetLemmatizer()
           
    def clean_text(self, text):
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'<.*?>', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def tokenize(self, text):
        if self.lowercase:
            text = text.lower()
        tokens = word_tokenize(text)
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.stopwords]
        if self.lemmatize:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        return tokens
    
    def preprocess(self, text):
        cleaned = self.clean_text(text)
        tokens = self.tokenize(cleaned)
        return ' '.join(tokens)

    def preprocess_dataframe(self,df, text_column='full_text'):
        df[f'{text_column}_processed'] = df[text_column].apply(self.preprocess)
        return df

def main(): # Test preprocessor with a sample text
    preprocessor = TextPreprocessor(
        remove_stopwords=True,
        lemmatize=True,
        lowercase=True
    )
    sample_text = """
    Breaking News: The economy is growing rapidly, and experts say that this 
    could lead to significant improvements in employment rates. However, 
    some analysts warn that inflation might increase as a result.
    """
    processed = preprocessor.preprocess(sample_text)
    print(f"\nProcessed: {processed}")
    
if __name__ == "__main__":
    main()
