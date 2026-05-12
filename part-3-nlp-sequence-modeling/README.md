# Part 3: NLP and Sequence Modeling Mini Project

## Project Overview

This repository contains a complete NLP mini project for classifying customer support messages by sentiment. It includes dataset exploration, text cleaning, vectorization, baseline modeling, sequence-model architecture design, evaluation outputs, and short conceptual explanations.

## Dataset Used

Dataset location: https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing

Working dataset file: `customer_support_text_classification.csv`

The dataset is a customer support text classification dataset. The input text column is `customer_message`, and the target column is `sentiment_label` with three classes: `positive`, `neutral`, and `negative`.

## Repository Structure

```text
part-3-nlp-sequence-modeling/
├── README.md
├── notebook.ipynb
├── requirements.txt
└── results/
    ├── model_evaluation.csv
    ├── model_evaluation.png
    ├── confusion_matrix.png
    └── sample_predictions.txt
```

## Task 1: Dataset Understanding

The dataset contains **1500 records** and **8 columns**.

Main columns used:

- `customer_message`: text input for the NLP model
- `sentiment_label`: target variable
- `channel`: customer support source channel
- `word_count`: message length indicator
- `urgent_flag`: optional urgency indicator

Class distribution:

- `neutral`: 524 records
- `negative`: 497 records
- `positive`: 479 records

Average text length: **12.72 words**.

## Task 2: Text Preprocessing

The preprocessing pipeline included:

1. Lowercasing all messages
2. Removing numbers, punctuation, and special characters
3. Tokenizing text into words
4. Removing common English stopwords
5. Preparing cleaned text for TF-IDF and Bag of Words vectorization
6. Designing padded/truncated sequences for the LSTM architecture

## Task 3: Text Vectorization

Text must be converted into numbers because machine learning models cannot directly understand raw words. Models learn mathematical patterns from vectors, matrices, and tensors.

Vectorization methods used:

- **TF-IDF**: used with Logistic Regression
- **Bag of Words**: used with Multinomial Naive Bayes
- **Tokenizer-based sequences**: explained for the LSTM sequence model design

TF-IDF is useful because it gives importance to words that are meaningful in a message but not overly common across all records. Sequence-based inputs are useful because they preserve the order of words.

## Task 4: Baseline Model

The main baseline model used was:

**TF-IDF Vectorizer + Logistic Regression**

Test performance:

- Accuracy: **1.0000**
- Weighted Precision: **1.0000**
- Weighted Recall: **1.0000**
- Weighted F1-score: **1.0000**

A second baseline was also tested:

**Bag of Words + Multinomial Naive Bayes**

Accuracy: **1.0000**

## Task 5: Sequence Model / Conceptual Architecture

A clear LSTM architecture was designed for sequence modeling:

```text
Input customer message
↓
Text cleaning and tokenization
↓
Integer sequence conversion
↓
Padding/truncation to fixed length
↓
Embedding layer
↓
LSTM recurrent layer
↓
Dense output layer
↓
Softmax prediction for positive, neutral, or negative sentiment
```

### Explanation of the LSTM pipeline

- **Input sequence:** each message is converted into a sequence of word indexes.
- **Embedding layer:** converts each word index into a dense vector representation.
- **LSTM layer:** reads the message in sequence and learns context from word order.
- **Output layer:** uses a dense layer with 3 output units for the 3 sentiment classes.
- **Loss function:** categorical cross-entropy or sparse categorical cross-entropy.
- **Evaluation metric:** accuracy and weighted F1-score.

This architecture is suitable because sentiment can depend on word order and context, not only on separate word counts.

## Task 6: Attention and Transformer Reflection

### Why RNNs struggle with long-term dependencies

RNNs read text step by step. In longer text, information from earlier words can become weak or lost by the time the model reaches later words. This makes it difficult for simple RNNs to remember long-range meaning.

### How LSTMs help with memory

LSTMs use gates to control what information should be remembered, updated, or forgotten. This helps them keep important information for longer sequences compared to basic RNNs.

### What attention solves in sequence-to-sequence tasks

Attention allows the model to focus on the most relevant words in the input instead of depending only on one final hidden state. This is very useful in translation, summarization, and question answering.

### Why transformers are important in modern NLP and Generative AI

Transformers use attention as their core mechanism. They can understand relationships between words even when the words are far apart. They are also highly scalable and form the foundation of many modern NLP and Generative AI systems.

## Final Interpretation

The TF-IDF + Logistic Regression model performed strongly because the dataset contains clear sentiment-related keywords and patterns. The sequence-model design shows how an LSTM can process messages in word order, which becomes important when context and sentence structure strongly affect meaning.
