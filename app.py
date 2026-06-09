import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import urllib.request
import json

print(" Loading dataset...")
df = pd.read_csv("dataset.csv")

def clean_text(text):
    text = str(text).lower()                 # Lowercase text
    text = re.sub(r'[^\w\s]', '', text)     # Remove punctuation
    return text

df['cleaned_text'] = df['text'].apply(clean_text)

# TF-IDF converts words into importance scores
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['cleaned_text'])
y = df['label']

print(" Training Risk Radar AI model...")
model = LogisticRegression()
model.fit(X, y)
print(" Model training complete!")

def scan_message(message_text):
    cleaned = clean_text(message_text)
    vectorized_msg = vectorizer.transform([cleaned])
    
    prediction = model.predict(vectorized_msg)[0]
    probabilities = model.predict_proba(vectorized_msg)[0]
    risk_probability = probabilities[1]
    
    print("\n" + "="*40)
    print(f"Incoming Feed: \"{message_text}\"")
    print(f"Risk Score:    {risk_probability:.2%}")
    
    if prediction[0] == 1 or risk_probability > 0.50:
        print(" ALERT: Potential project risk or blocker detected!")
        send_slack_alert(message_text, risk_probability)
    else:
        print(" CLEAR: Routine update.")
    print("="*40)

def send_slack_alert(message_text, risk_score):
    slack_webhook_url = "https://slack.com"
    
    payload = {
        "text": f" *Risk Radar Alert* \n"
                f"*Detected Issue:* \"{message_text}\"\n"
                f"*AI Confidence Score:* {risk_score:.2%}\n"
                f" _Action Required: Please review the associated project pipeline._"
    }
    
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        slack_webhook_url, 
        data=data, 
        headers={'Content-Type': 'application/json'}
    )
    
    try:
        with urllib.request.urlopen(req) as response:
            if response.getcode() == 200:
                print(" Alert successfully beamed to Slack channel!")
    except Exception as e:
        # Fails gracefully if no live webhook URL is configured yet
        print(f" Slack notification skipped (Webhook URL not configured).")

if __name__ == "__main__":
    scan_message("I am currently writing the unit tests for the frontend.")
    
    scan_message("The backend endpoints are delayed and blocking our launch next week.")
