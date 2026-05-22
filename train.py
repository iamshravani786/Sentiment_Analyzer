import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# 1. Load Data
df = pd.read_csv('reviews.csv')

# 2. Convert text to numbers (the computer can't read words, only numbers!)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['text'])
y = df['sentiment']

# 3. Train the Model
model = LogisticRegression()
model.fit(X, y)

# 4. Save the "Brain" (model) and the "Translator" (vectorizer)
joblib.dump(model, 'sentiment_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')

print("✅ Model trained and files saved successfully!")