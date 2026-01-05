import pickle
from tensorflow.keras.models import load_model

def load_aspek_model():
    model = load_model("models/aspek/model_aspek.h5")
    tokenizer = pickle.load(open("models/aspek/tokenizer_aspek.pkl", "rb"))
    label_encoder = pickle.load(open("models/aspek/label_encoder_aspek.pkl", "rb"))
    return model, tokenizer, label_encoder

def load_sentimen_model():
    model = load_model("models/sentimen/model_sentimen.h5")
    tokenizer = pickle.load(open("models/sentimen/tokenizer_sentimen.pkl", "rb"))

    sentiment_labels = ["Negatif", "Positif"]

    return model, tokenizer, sentiment_labels
