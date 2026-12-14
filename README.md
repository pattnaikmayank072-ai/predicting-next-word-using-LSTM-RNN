# Next-Word Prediction Using LSTM RNN

A deep learning NLP web application built with **TensorFlow/Keras** and **Streamlit** that predicts the next word in a given text sequence. The model is trained on William Shakespeare's *Hamlet* using an Embedding layer, stacked LSTM layers, Dropout regularization, and Early Stopping.

---

## Features
* **Deep Learning Text Generation:** Uses a Long Short-Term Memory (LSTM) recurrent neural network to learn sequential word patterns.
* **Interactive Web Interface:** Built with Streamlit for real-time next-word predictions from custom user prompts.
* **Keras 3 Compatibility:** Includes backward-compatible model and tokenizer loading for legacy Keras 2 `.h5` and `.pickle` artifacts.
* **End-to-End Workflow:** Includes both the training notebook (`experiemnts.ipynb`) and deployment script (`app.py`).

---

## Tech Stack
* **Language:** Python 3.12
* **Deep Learning:** TensorFlow / Keras
* **NLP & Data Processing:** NumPy, Scikit-Learn, Keras Tokenizer
* **Web Framework:** Streamlit

---

## Project Structure
```text
├── app.py                  # Streamlit web application for inference
├── experiemnts.ipynb       # Jupyter Notebook for data preprocessing & LSTM training
├── hamlet.txt              # Training corpus (Shakespeare's Hamlet)
├── next_word_lstm.h5       # Saved trained LSTM model weights
├── tokenizer.pickle        # Serialized Keras word tokenizer
├── requirements.txt        # Project dependencies
├── .gitignore              # Ignored files and virtual environments
└── LICENSE                 # Repository license
```

---

## Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com
cd predicting-next-word-using-LSTM-RNN
```

### 2. Create & Activate a Virtual Environment
```bash
python -m venv .venv

# On Windows:
.venv\Scripts\activate

# On macOS/Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit App
```bash
streamlit run app.py
```
Open your browser and go to `http://localhost:8501` to test the model.

---

## How It Works
1. **Text Preprocessing:** The *Hamlet* text is converted to lowercase and tokenized into integer word sequences.
2. **N-Gram Sequence Generation:** Input sequences are padded to a uniform length (`max_sequence_len - 1`) with the following word as the target label.
3. **Model Architecture:**
   * `Embedding` layer for dense word vector representations
   * Two `LSTM` layers with `Dropout` to capture sequential context and prevent overfitting
   * `Dense` output layer with `softmax` activation across the vocabulary
4. **Inference:** User input is tokenized, padded, and passed through `model.predict()` to output the highest-probability next word.

---

## License
This project is licensed under the terms of the `LICENSE` file included in this repository.
