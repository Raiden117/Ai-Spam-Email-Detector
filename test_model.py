import torch
from transformers import BertTokenizer, BertForSequenceClassification

# Load trained model + tokenizer
model_path = "model/saved/"

model = BertForSequenceClassification.from_pretrained(model_path)
tokenizer = BertTokenizer.from_pretrained(model_path)

model.eval()  # set model to evaluation mode

def predict_spam(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        prediction = torch.argmax(logits, dim=1).item()
    return "Spam 🚫" if prediction == 1 else "Not Spam ✅"

# --- test your model ---
samples = [
    "Subject: Last Day!, buy this merch for free, just clikc the link below to avail the offer!!"

]

for s in samples:
    print(f"{s} → {predict_spam(s)}")
