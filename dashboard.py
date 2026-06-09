import streamlit as st
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="AI Risk Radar", layout="wide")
st.title("AI Project Risk Radar")
st.write("Scan project logs, chats, and tickets automatically to detect blockers early.")

@st.cache_resource
def load_and_train_model():
    df = pd.read_csv("dataset.csv")
    df['cleaned_text'] = df['text'].apply(lambda x: str(x).lower().replace('[^\w\s]', ''))
    
    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform(df['cleaned_text'])
    y = df['label']
    
    model = LogisticRegression()
    model.fit(X, y)
    return vectorizer, model

vectorizer, model = load_and_train_model()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Scan a Live Feed Entry")
    user_input = st.text_area("Paste chat log, email text, or Jira updates here:", 
                              placeholder="Type something here...")
    
    if st.button("Run Risk Analysis"):
        if user_input.strip() != "":
            cleaned = str(user_input).lower()
            vectorized_msg = vectorizer.transform([cleaned])
            
            prediction = model.predict(vectorized_msg)
            probability = model.predict_proba(vectorized_msg)[0][1]
            
            st.metric(label="Risk Probability Assessment", value=f"{probability:.2%}")
            
            if prediction[0] == 1 or probability > 0.50:
                st.error(" ALERT: Highly probable risk or structural blocker detected!")
            else:
                st.success(" CLEAR: This entry appears to be a routine project update.")
        else:
            st.warning("Please type or paste some text content first!")

with col2:
    st.subheader(" Base System Context Data")
    st.write("Current training data points stored within the framework:")
    raw_df = pd.read_csv("dataset.csv")
    st.dataframe(raw_df, use_container_width=True)
