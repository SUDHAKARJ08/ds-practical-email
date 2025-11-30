import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import os

# Ensure NLTK data is available
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

# Set page config
st.set_page_config(page_title="Email Spam Classifier", page_icon="📧", layout="centered")

# Custom CSS
st.markdown("""
<style>
    .main {
        background-color: #f0f2f6;
    }
    .stButton>button {
        color: gray;
        background-color: #ff4b4b;
        border-radius: 10px;
        height: 3em;
        width: 100%;
    }
    .stTextArea>div>div>textarea {
        background-color: #ffffff;
        color: #000000;
        border-radius: 10px;
    }
    h1 {
        color: #ff4b4b;
        text-align: center;
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        margin-top: 20px;
    }
    .spam {
        background-color: #ffcccc;
        color: #cc0000;
        border: 2px solid #cc0000;
    }
    .ham {
        background-color: #ccffcc;
        color: #006600;
        border: 2px solid #006600;
    }
</style>
""", unsafe_allow_html=True)

st.title("📧 Email Spam Classifier")
st.write("Enter an email message below to check if it's Spam or Ham (Not Spam).")

# Preprocessing function
def preprocess_text(text):
    ps = PorterStemmer()
    text = text.lower()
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

# Load model and vectorizer
@st.cache_resource
def load_model():
    try:
        tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
        model = pickle.load(open('spam_model.pkl', 'rb'))
        return tfidf, model
    except FileNotFoundError:
        return None, None

tfidf, model = load_model()

if tfidf is None or model is None:
    st.error("Model files not found! Please run 'train_model.py' first.")
else:
    # Input area
    input_sms = st.text_area("Enter the message", height=150)

    if st.button('Predict'):
        if input_sms:
            # 1. Preprocess
            transformed_sms = preprocess_text(input_sms)
            # 2. Vectorize
            vector_input = tfidf.transform([transformed_sms])
            # 3. Predict
            result = model.predict(vector_input)[0]
            
            # 4. Display
            if result == 1:
                st.markdown('<div class="result-box ham">Not Spam (Ham)</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="result-box spam">Spam Detected!</div>', unsafe_allow_html=True)
        else:
            st.warning("Please enter a message to classify.")

st.markdown("---")
st.markdown("Created with ❤️ using Streamlit")
