from django.shortcuts import render

# Create your views here.

from django.shortcuts import render
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

    # Download NLTK data (cached in Django environment)
nltk.download('punkt')
nltk.download('stopwords')

    # Load model and vectorizer from models/ directory
with open('models/spam_model.pkl', 'rb') as f:
        model = pickle.load(f)
with open('models/tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)

    # Preprocess text
def preprocess_text(text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        tokens = word_tokenize(text)
        stop_words = set(stopwords.words('english'))
        tokens = [token for token in tokens if token not in stop_words]
        return ' '.join(tokens)

def index(request):
        result = None
        if request.method == 'POST':
            email_text = request.POST.get('email_text', '')
            if email_text.strip():
                processed_text = preprocess_text(email_text)
                email_tfidf = vectorizer.transform([processed_text])
                prediction = model.predict(email_tfidf)[0]
                result = prediction.upper()
        return render(request, 'spam_checker/email_checker.html', {'result': result})