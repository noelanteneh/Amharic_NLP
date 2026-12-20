import re 
import unicodedata
import joblib
import pandas as pd
import streamlit as st

def clan_text(text):
  text = unicodedata.normalize('NFC', text)
  text = re.sub(r'http\S+|www\.\S+', ' ', text)
  text = re.sub(r'\S+@\S+', ' ', text)
  text = text.lower()
  text = re.sub(r'[^\u1200-\u135Aa-z\s]', ' ', text)
  text = re.sub(r'\s+', ' ', text).strip()
  return text
@st.cache_resource
def load_files():
  model=joblib.load('amharic_news_model.pkl')
  tfidf=joblib.load('tfidf_vectorizer.pkl')
  le=joblib.load('label_encoder.pkl')
  return model,tfidf,le

model,tfidf,le=load_files()
st.title("Amharic News Classifier")
headline=st.text_input("Headline(optional)")
article=st.text_area("Article",height=200)
if st.button("predict"):
  text=clan_text(headline + ' '+article)
  if len(text.split())<10:
    st.warning("Please enter at least 10 Amharic words.")
  else:
    X=tfidf.transform([text])
    pred=model.predict(X)[0]
    st.success("Category:"+le.inverse_transform([pred])[0])
  
