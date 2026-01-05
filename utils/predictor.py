import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_LEN = 100

def predict_aspek(text, model, tokenizer, label_encoder):
    seq = tokenizer.texts_to_sequences([text])
    pad = pad_sequences(seq, maxlen=MAX_LEN, padding="post")

    probs = model.predict(pad)
    idx = np.argmax(probs, axis=1)[0]

    label = label_encoder.inverse_transform([idx])[0]
    confidence = float(np.max(probs))

    return label, confidence

def predict_sentimen(text, model, tokenizer, sentiment_labels):
    seq = tokenizer.texts_to_sequences([text])
    pad = pad_sequences(seq, maxlen=MAX_LEN, padding="post")

    probs = model.predict(pad)
    idx = np.argmax(probs, axis=1)[0]

    label = sentiment_labels[idx]
    confidence = float(np.max(probs))

    return label, confidence
