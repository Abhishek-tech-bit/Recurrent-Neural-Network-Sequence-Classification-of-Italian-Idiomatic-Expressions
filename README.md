# Recurrent-Neural-Network-Sequence-Classification-of-Italian-Idiomatic-Expressions
Recurrent Neural Network (RNN) sequence classification of Italian idiomatic expressions using Vanilla RNN and LSTM, with a TF-IDF + Logistic Regression baseline, leakage-safe preprocessing, sequence-length analysis, training curves, and error evaluation.
Italian Idiom Sequence Classification using RNN and LSTM
Project Title
Recurrent Neural Network (RNN) Sequence Classification of Italian Idiomatic Expressions
Student
B. Abhishek
- Program: B.Tech – Computer Science and Engineering
- Year: 1st Year
- University: Central University of Andhra Pradesh
Project Overview
This project investigates sequence modeling for multi-class classification of Italian idiomatic expressions. It compares a classical non-recurrent text baseline with two recurrent neural network architectures:
1. TF-IDF + Logistic Regression
2. Vanilla RNN (SimpleRNN)
3. LSTM (Long Short-Term Memory)
The project emphasizes leakage-safe evaluation, tokenization, padding/truncation, recurrent architecture comparison, sequence-length analysis, learning curves, and error diagnostics.
Dataset
Source file used during development:

it_corpus_all.csv

The original corpus contained 7,533 rows and 11 columns.

After selecting idiom classes with at least 50 samples, exact duplicate removal, and deduplication by submission text for leakage prevention, the final modeling dataset contained 7,166 unique submissions across 24 classes.
Final split
- Training: 5,016
- Validation: 1,075
- Test: 1,075
The split was stratified and performed after removing repeated submission strings so that identical text did not cross train/validation/test boundaries.
Preprocessing
The text pipeline was:

Submission text → training-only tokenizer → integer sequences → OOV handling → padding/truncation → embedding → classifier

Key settings:
- MAX_LEN = 18
- Post-padding
- Post-truncation
- OOV token
- Tokenizer fitted on training data only
- mask_zero=True in the embedding layer
Models
1. TF-IDF + Logistic Regression
- Word + bigram features
- max_features = 10,000
- Logistic Regression with max_iter = 1000
2. Vanilla RNN
Embedding(64) → SimpleRNN(64) → Dropout(0.3) → Dense(24, softmax)

Trainable parameters: 363,352
3. LSTM
Embedding(64) → LSTM(64) → Dropout(0.3) → Dense(24, softmax)

Trainable parameters: 388,120
Training
The recurrent models used:
- Loss: Sparse categorical cross-entropy
- Optimizer: Adam
- Learning rate: 0.001
- Dropout: 0.3
- Early stopping: validation loss, patience 3, restore best weights
Important: Gradient clipping was not enabled in the reported main runs. This is documented as a limitation rather than being claimed as an implemented feature.
Final Results
Model	Accuracy	Precision	Recall	F1-score
TF-IDF + Logistic Regression	99.81%	99.82%	99.81%	99.81%
LSTM	98.70%	98.74%	98.70%	98.71%
Vanilla RNN	98.51%	98.55%	98.51%	98.50%


Sequence-Length Analysis
Sequence group	Samples	Vanilla RNN	LSTM
Short (1–8)	311	99.68%	100.00%
Medium (9–14)	639	99.37%	99.06%
Long (15–18)	97	93.81%	94.85%
Very Long (19+)	28	82.14%	89.29%


The most important recurrent finding is that LSTM is more robust than Vanilla RNN on longer sequences. For the 19+ word group, LSTM leads by 7.15 percentage points.
Error Analysis
- Vanilla RNN test errors: 16
- LSTM test errors: 14
Representative confusions included:
- mandare a casa ↔ portare a casa
- buttare giù ↔ buttare al vento
- tirare su ↔ related idiom classes
- brancolare nel buio ↔ other contextually similar classes
These errors show that closely related wording and insufficient long-context information can make idiom classification difficult.
Key Conclusion
The TF-IDF baseline achieved the best overall test accuracy, showing that lexical features are highly informative for this dataset.

Among recurrent models, LSTM outperformed Vanilla RNN, especially on long sequences. This demonstrates why recurrent architecture choice and sequence-length analysis are important even when overall accuracy is already high.
Project Structure
rnn-italian-idiom-classification/
│
├── README.md
├── notebooks/
│   └── RNN_Italian_Idiom_Classification.ipynb
│
├── reports/
│   └── B_Abhishek_RNN_Sequence_Classification_Project_Report.pdf
│
└── figures/
    ├── model_comparison.png
    ├── sequence_length_analysis.png
    ├── rnn_accuracy_curve.png
    ├── lstm_accuracy_curve.png
    └── error_count.png
Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- scikit-learn
- TensorFlow
- Keras
- Google Colab
How to Run
1. Open the notebook in Google Colab.
2. Upload or mount the dataset as required by the notebook.
3. Run the cells from top to bottom.
4. Verify the leakage checks before training.
5. Train/evaluate the baseline and recurrent models.
6. Generate the evaluation figures.
Limitations and Future Work
- Gradient clipping should be tested in a controlled follow-up experiment.
- Larger sequence lengths could reduce information loss caused by truncation.
- A GRU could be added as a third recurrent architecture.
- Class-wise metrics and confusion analysis can be expanded.
- More advanced language representations could be compared with the recurrent models.
Academic Note
This repository documents an academic RNN sequence-classification project developed as part of B.Tech Computer Science and Engineering study at the Central University of Andhra Pradesh.
