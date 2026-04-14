# **Text Generation System using RNN and LSTM**

## **Overview**  
This project develops a deep learning-based text generation system using Recurrent Neural Networks (RNN) and Long Short-Term Memory (LSTM) models.  

The system learns patterns from textual data and predicts the next word in a sequence, enabling it to generate meaningful text. The project covers the complete deep learning lifecycle, including text preprocessing, sequence generation, model training, evaluation, and deployment through Streamlit applications.

---

## **Problem Statement**  
Text generation is a key task in Natural Language Processing (NLP) with applications in chatbots, content creation, autocomplete systems, and more.  

The objective of this project is to build a model capable of understanding language patterns and generating coherent text based on user input.

---

## **Dataset**  
- Dataset: Custom text dataset  
- File: `Dataset.txt`  

### **Target Variable**  
- Next word prediction (Sequential text generation)  

---

## **Tools and Technologies**  
- **Python**  
- **NumPy** for numerical operations  
- **TensorFlow / Keras** for deep learning  
- **Pickle** for saving tokenizer and sequence data  
- **Streamlit** for deployment  

---

## **Exploratory Data Analysis**  
- Text cleaning and normalization  
- Conversion to lowercase  
- Tokenization of text data  
- Vocabulary size analysis  
- Sequence pattern understanding  

---

## **Data Preprocessing**  

### **Text Processing**  
- Tokenization using Keras Tokenizer  
- Conversion of text into sequences  
- Creation of n-gram sequences  

### **Sequence Handling**  
- Padding sequences to ensure equal length  
- Splitting into input (X) and target (y)  

### **Encoding**  
- One-hot encoding of output labels  

---

## **Deep Learning Models**  

### **Model Types**  
- Simple RNN  
- LSTM  

### **Architecture Highlights**  

#### **RNN Model**  
- Embedding layer for word representation  
- Multiple SimpleRNN layers  
- Dense output layer with softmax activation  

#### **LSTM Model**  
- Embedding layer  
- Stacked LSTM layers  
- Dropout for regularization  
- Dense output layer  

---

## **Model Evaluation**  

### **Metrics Used**  
- Loss (Categorical Crossentropy)  

### **Result**  
The LSTM model demonstrates better performance in capturing long-term dependencies compared to the Simple RNN model, resulting in more coherent text generation.

---

## **Final Models**  
- RNN Model: `rnn_model.h5`  
- LSTM Model: `lstm_model.h5`  

### **Additional Artifacts**  
- Tokenizer: `tokenizer.pkl`  
- Max Sequence Length: `max_seq_len.pkl`  

---

## **Prediction Pipeline**  
- Accepts user input text  
- Converts text into token sequences  
- Applies padding  
- Predicts next word  
- Generates:  
  - Next word prediction  
  - Multi-word text generation  

---

## **Streamlit Applications**  

### **1. Training and Prediction App**  
File: `Lstm.py`  

#### **Features**  
- Train RNN and LSTM models  
- Choose between models  
- Predict next word  
- Interactive UI  

### **2. Text Generation App**  
File: `RNN_app.py`  

#### **Features**  
- Input seed text  
- Select number of words to generate  
- Generate continuous text sequence  
- Real-time output  

### **Run the Apps**  
```bash
streamlit run Lstm.py
streamlit run RNN_app.py
pip install numpy tensorflow streamlit pickle-mixin
