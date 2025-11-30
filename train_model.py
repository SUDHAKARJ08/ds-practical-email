import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import os

# Download necessary NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

def preprocess_text(text):
    ps = PorterStemmer()
    text = text.lower()
    # If punkt fails, simple split
    try:
        text = nltk.word_tokenize(text)
    except:
        text = text.split()
    
    y = []
    for i in text:
        if i.isalnum():
            y.append(i)
    
    text = y[:]
    y.clear()
    
    try:
        stop_words = stopwords.words('english')
    except:
        stop_words = []

    for i in text:
        if i not in stop_words and i not in string.punctuation:
            y.append(i)
            
    text = y[:]
    y.clear()
    
    for i in text:
        y.append(ps.stem(i))
    
    return " ".join(y)

def train_and_save_model():
    print("Loading dataset...")
    try:
        df = pd.read_csv('spam mail.csv', encoding='latin-1')
    except FileNotFoundError:
        df = pd.read_csv(r'c:/Users/Vishn/Videos/sudhakar ds/spam mail.csv', encoding='latin-1')

    print("Preprocessing data...")
    df = df.where((pd.notnull(df)),'')
    
    # Map Category
    df.loc[df['Category'] == 'spam', 'Category',] = 0
    df.loc[df['Category'] == 'ham', 'Category',] = 1
    
    X = df['Masseges']
    Y = df['Category']
    
    print("Vectorizing...")
    X_transformed = X.apply(preprocess_text)
    
    feature_extraction = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)
    X_features = feature_extraction.fit_transform(X_transformed)
    
    Y = Y.astype('int')
    
    print("Training model...")
    model = MultinomialNB()
    model.fit(X_features, Y)
    
    print("Saving model and vectorizer...")
    with open('spam_model.pkl', 'wb') as f:
        pickle.dump(model, f)
        
    with open('vectorizer.pkl', 'wb') as f:
        pickle.dump(feature_extraction, f)
        
    print("Done! Model saved to spam_model.pkl and vectorizer.pkl")

if __name__ == "__main__":
    train_and_save_model()
