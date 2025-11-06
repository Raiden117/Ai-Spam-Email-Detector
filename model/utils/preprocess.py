import pandas as pd

def load_data():
    df = pd.read_csv("dataset/spam_ham_dataset.csv", encoding='latin-1')
    df = df[['text', 'label_num']]   # use numeric label
    df = df.dropna()
    df = df.rename(columns={'label_num': 'label'})
    return df
