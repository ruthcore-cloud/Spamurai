import nltk
import streamlit as st
import pickle 
from nltk.corpus import stopwords
import string
from nltk.stem.porter import PorterStemmer
ps=PorterStemmer()


def transform_text(text):
    text = text.lower() #Lower case
    text = nltk.word_tokenize(text)#Tokenization
    
    y = []
    for i in text:
        if i.isalnum():
            y.append(i)
    
    text = y[:]
    y.clear()
    
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)
            
    text = y[:]
    y.clear()
    
    for i in text:
        y.append(ps.stem(i))
    
            
    return " ".join(y)

tfidf=pickle.load(open('vectorizer.pkl','rb'))
model=pickle.load(open('model.pkl','rb'))
st.title("Email/SMS Spam Classifier")
input_sms = st.text_area("Enter the message")
if st.button('Predict'):
    transform_sms=transform_text(input_sms)#1.preprocess
    vector_input=tfidf.transform([transform_sms])#  2.vectorize 
    result=model.predict(vector_input)[0]#  3.predict 
    if result==1:
        st.header("spam")
    else:
        st.header("not spam")# 4.display

