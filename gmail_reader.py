from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
import base64
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from email.header import decode_header

# Gmail API permissions
SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']

# 🔹 Load trained model + tokenizer
model_path = "model/saved/"
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)
model.eval()

def decode_mime_header(header_value):
    """Decode encoded subject lines like =?UTF-8?Q?...?="""
    decoded_parts = decode_header(header_value)
    full_subject = ""
    for part, enc in decoded_parts:
        if isinstance(part, bytes):
            try:
                full_subject += part.decode(enc or "utf-8", errors="ignore")
            except Exception:
                full_subject += part.decode("utf-8", errors="ignore")
        else:
            full_subject += part
    return full_subject.strip()

def predict_spam(text):
    """Predict spam / not spam from subject using BERT"""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        prediction = torch.argmax(logits, dim=1).item()
    return "🚫 Spam" if prediction == 1 else "✅ Not Spam"

def get_gmail_service():
    """Authenticate and return Gmail API service"""
    flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
    creds = flow.run_local_server(port=0)
    service = build('gmail', 'v1', credentials=creds)
    return service

def fetch_latest_emails(max_results=5):
    """Fetch latest emails (full subject + spam check)"""
    service = get_gmail_service()
    results = service.users().messages().list(userId='me', maxResults=max_results).execute()
    messages = results.get('messages', [])
    emails = []

    for msg in messages:
        msg_data = service.users().messages().get(userId='me', id=msg['id'], format='metadata', metadataHeaders=['Subject']).execute()
        subject = ""
        for header in msg_data['payload']['headers']:
            if header['name'] == 'Subject':
                subject = decode_mime_header(header['value'])
                break

        label = predict_spam(subject)
        emails.append({
            "subject": subject,
            "label": label
        })
    return emails


if __name__ == "__main__":
    mails = fetch_latest_emails(10)
    for idx, m in enumerate(mails, start=1):
        print(f"\n📩 Email {idx}")
        print(f"Subject: {m['subject']}")
        print(f"Prediction: {m['label']}")
        print("-" * 60)
