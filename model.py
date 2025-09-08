import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('EmotionTrain_NLP.txt',sep=';',header=None,names=['Text','Emotion'])

print(df.head())

df.isnull().sum()

df['Emotion'].value_counts()

Unique_emotion = df['Emotion'].unique()
Unique_emotion
emotion_number = {}
i = 0
for col in Unique_emotion:
  emotion_number[col] = i
  i+=1
emotion_number
df['Emotion'] = df['Emotion'].map(emotion_number)
df

df['Text'] = df['Text'].apply(lambda x : x.lower())

"""## Removing punctuations"""

import string

def remove_punc(txt):
  return txt.translate(str.maketrans('','',string.punctuation))

df['Text'] = df['Text'].apply(remove_punc)

def remove_emojis(txt):
    new = ""
    for i in txt:
        if i.isascii():
            new += i
    return new

df['Text'] = df['Text'].apply(remove_emojis)

"""## Removing stopwords using nltk"""

import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download('punkt')
nltk.download('punktTab')
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

df.loc[1,'Text']

def remove(txt):
  words = txt.split()
  cleaned = []
  for i in words:
    if not i in stop_words:
      cleaned.append(i)

  return ' '.join(cleaned)

df['Text'] = df['Text'].apply(remove)

df.loc[1]['Text']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(df['Text'], df['Emotion'], test_size=0.20, random_state=42)

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Bag of words for converting into numbers
bow_vectorizer = CountVectorizer()
X_train_bow = bow_vectorizer.fit_transform(X_train)
X_test_bow = bow_vectorizer.transform(X_test)


nb_model = MultinomialNB()
nb_model.fit(X_train_bow, y_train)


pred_bow = nb_model.predict(X_test_bow)
print(accuracy_score(y_test, pred_bow))

"""## Tf-Idf for converting into numbers"""

tfidf_vectorizer = TfidfVectorizer()
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

nb2_model = MultinomialNB()
nb2_model.fit(X_train_tfidf,y_train)

y_pred = nb2_model.predict(X_test_tfidf)

print(accuracy_score(y_test, y_pred))

from sklearn.linear_model import LogisticRegression

logistic_model = LogisticRegression(max_iter=1000)

logistic_model.fit(X_train_tfidf,y_train)

log_pred = logistic_model.predict(X_test_tfidf)

print(accuracy_score(y_test,log_pred ))

from sklearn.metrics import classification_report,confusion_matrix
print(classification_report(y_test,log_pred))
# print(confusion_matrix(y_test,log_pred))

import joblib

joblib.dump(logistic_model,'SentimentAnalysis.pkl')
joblib.dump(tfidf_vectorizer,'vectorizer.pkl')