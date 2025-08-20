import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle
import os

  # Ensure NLTK resources are available
try:
      nltk.data.find('tokenizers/punkt')
      nltk.data.find('corpora/stopwords')
except LookupError:
      nltk.download('punkt')
      nltk.download('stopwords')

  # Preprocess text
def preprocess_text(text):
      text = text.lower()
      text = re.sub(r'[^a-zA-Z\s]', '', text)
      tokens = word_tokenize(text)
      stop_words = set(stopwords.words('english'))
      tokens = [token for token in tokens if token not in stop_words]
      return ' '.join(tokens)

  # Load and prepare data (assuming 'email.csv' has 'Message' and 'Category' columns)
df = pd.read_csv('email.csv')
df['Message'] = df['Message'].apply(preprocess_text)

  # Train model
X = df['Message']
y = df['Category']
X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)

model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

  # Save model and vectorizer to models/ directory
os.makedirs('models', exist_ok=True)
with open('models/spam_model.pkl', 'wb') as f:
      pickle.dump(model, f)
with open('models/tfidf_vectorizer.pkl', 'wb') as f:
      pickle.dump(vectorizer, f)

print("Pickle files created: models/spam_model.pkl and models/tfidf_vectorizer.pkl")