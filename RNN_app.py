import streamlit as st
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model
model = tf.keras.models.load_model("rnn_text_generator.h5")

# Load tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Load max sequence length
with open("max_seq_len.pkl", "rb") as f:
    max_seq_len = pickle.load(f)


# Function to generate text
def generate_text(seed_text, next_words):
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=max_seq_len-1, padding='pre')

        predicted = np.argmax(model.predict(token_list, verbose=0), axis=-1)

        output_word = ""
        for word, index in tokenizer.word_index.items():
            if index == predicted:
                output_word = word
                break

        seed_text += " " + output_word

    return seed_text


# Streamlit UI
st.title("🧠 RNN Text Generator")
st.write("Generate text using your trained RNN model")

# Input box
seed_text = st.text_input("Enter starting text:", "Machine Learning")

# Slider
num_words = st.slider("Number of words to generate:", 1, 200, 10)

# Button
if st.button("Generate Text"):
    result = generate_text(seed_text, num_words)
    st.subheader("Generated Text:")
    st.write(result)