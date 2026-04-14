import streamlit as st
import numpy as np
import tensorflow as tf
import pickle

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, SimpleRNN, Dense, Embedding, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.title("🧠 Text Generation using RNN & LSTM")

# =========================
# Load Dataset
# =========================
@st.cache_data
def load_data():
    with open("Dataset.txt") as f:
        return f.read().lower()

data = load_data()

# =========================
# Train Models
# =========================
def train_models():
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts([data])

    total_words = len(tokenizer.word_index) + 1

    input_sequences = []
    for line in data.split("\n"):
        token_list = tokenizer.texts_to_sequences([line])[0]

        for i in range(1, len(token_list)):
            input_sequences.append(token_list[:i+1])

    max_seq_len = max(len(seq) for seq in input_sequences)

    input_sequences = pad_sequences(input_sequences, maxlen=max_seq_len, padding='pre')

    X = input_sequences[:, :-1]
    y = tf.keras.utils.to_categorical(input_sequences[:, -1], num_classes=total_words)

    # RNN Model
    rnn_model = Sequential([
        Embedding(total_words, 100, input_length=max_seq_len-1),
        SimpleRNN(150, return_sequences=True),
        SimpleRNN(100),
        Dense(total_words, activation='softmax')
    ])

    rnn_model.compile(optimizer='adam', loss='categorical_crossentropy')
    rnn_model.fit(X, y, epochs=5, batch_size=32, verbose=1)
    rnn_model.save("rnn_model.h5")

    # LSTM Model
    lstm_model = Sequential([
        Embedding(total_words, 128, input_length=max_seq_len-1),
        LSTM(256, return_sequences=True),
        Dropout(0.2),
        LSTM(128),
        Dense(total_words, activation='softmax')
    ])

    lstm_model.compile(loss='categorical_crossentropy', optimizer='adam')
    lstm_model.fit(X, y, epochs=5, batch_size=32, verbose=1)
    lstm_model.save("lstm_model.h5")

    pickle.dump(tokenizer, open("tokenizer.pkl", "wb"))
    pickle.dump(max_seq_len, open("max_seq_len.pkl", "wb"))

    return "Training Complete!"

# =========================
# Prediction Function
# =========================
def predict_next_word(model, tokenizer, max_seq_len, text):
    token_list = tokenizer.texts_to_sequences([text])[0]
    token_list = pad_sequences([token_list], maxlen=max_seq_len-1, padding='pre')

    predicted = np.argmax(model.predict(token_list), axis=-1)

    for word, index in tokenizer.word_index.items():
        if index == predicted:
            return word

    return ""

# =========================
# UI Controls
# =========================
if st.button("Train Models"):
    st.write(train_models())

# Load saved assets
try:
    tokenizer = pickle.load(open("tokenizer.pkl", "rb"))
    max_seq_len = pickle.load(open("max_seq_len.pkl", "rb"))
    rnn_model = load_model("rnn_model.h5")
    lstm_model = load_model("lstm_model.h5")

    st.success("Models Loaded Successfully!")

    user_input = st.text_input("Enter a sentence:","Machine Learning")

    model_choice = st.selectbox("Choose Model", ["RNN", "LSTM"])

    if st.button("Predict Next Word"):
        if model_choice == "RNN":
            word = predict_next_word(rnn_model, tokenizer, max_seq_len, user_input)
        else:
            word = predict_next_word(lstm_model, tokenizer, max_seq_len, user_input)

        st.write("Next word:", word)

except:
    st.warning("Train the model first!")

