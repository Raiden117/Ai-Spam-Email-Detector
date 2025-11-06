import torch
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from model.utils.preprocess import load_data
import os
import pickle

# 1️⃣ Load dataset
df = load_data()

# 2️⃣ Split text and labels
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['text'].tolist(),
    df['label'].tolist(),
    test_size=0.2,
    random_state=42
)

# 3️⃣ Load pre-trained BERT tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# 4️⃣ Tokenize text data
train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=128)

# 5️⃣ Create a PyTorch dataset class
class EmailDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

# 6️⃣ Convert to dataset format
train_dataset = EmailDataset(train_encodings, train_labels)
test_dataset = EmailDataset(test_encodings, test_labels)

# 7️⃣ Load BERT model for classification
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

# 8️⃣ Define training configuration
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=1,           # increase to 2–3 later
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    evaluation_strategy='epoch',
    save_strategy='no',
    logging_dir='./logs',
    logging_steps=10
)

# 9️⃣ Trainer handles the training loop automatically
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

# 🔟 Start training
trainer.train()

# 11️⃣ Save the model and tokenizer
os.makedirs("model/saved", exist_ok=True)
model.save_pretrained("model/saved")
tokenizer.save_pretrained("model/saved")

# Save tokenizer using pickle too (for Flask app later)
with open("model/saved/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("✅ Training complete! Model and tokenizer saved in 'model/saved' folder.")
