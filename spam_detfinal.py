import pandas as pd
import nltk
import pickle
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score

# ---------- setup ----------
ps = PorterStemmer()
STOPWORDS = set(stopwords.words('english'))

# ---------- load data ----------
df = pd.read_csv("spam.csv", encoding="latin-1")
df = df.drop(columns=["Unnamed: 2","Unnamed: 3","Unnamed: 4"])
df = df.rename(columns={'v1':'target','v2':'text'})
df['target'] = LabelEncoder().fit_transform(df['target'])
df = df.drop_duplicates(keep="first")

# ---------- text preprocessing ----------
def transform_text(text):
    text = text.lower()
    words = nltk.word_tokenize(text)
    words = [w for w in words if w.isalnum() and w not in STOPWORDS]
    words = [ps.stem(w) for w in words]
    return " ".join(words)

df['transformed_text'] = df['text'].apply(transform_text)

# ---------- vectorization ----------
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(df['transformed_text'])
y = df['target']

# ---------- train ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

model = MultinomialNB()
model.fit(X_train, y_train)

# ---------- evaluate ----------
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))

# ---------- save ----------
pickle.dump(tfidf, open("vectorizer.pkl", "wb"))
pickle.dump(model, open("model.pkl", "wb"))

print("Model & vectorizer saved")
