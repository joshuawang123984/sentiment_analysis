Sentiment Analysis with LSTM
This project implements a sentiment analysis model using a Long Short-Term Memory (LSTM) neural network in PyTorch. The model classifies text data into positive, neutral, or negative sentiments based on a dataset of labeled text samples.
Overview
The code processes text data, tokenizes it, builds a vocabulary, and trains an LSTM model to predict sentiment. It supports both training on a labeled dataset and making predictions on new text inputs provided via a CSV file.
Features

Dataset: Custom data class to preprocess text and labels into tensors.
Model: LSTM-based neural network with an embedding layer, LSTM layer, and fully connected layer.
Training: Uses Adam optimizer and Mean Squared Error (MSE) loss for regression-based sentiment prediction.
Prediction: Supports inference on new text data provided via a CSV file.
Dependencies: PyTorch, NLTK, Pandas, and NumPy.


Dataset
The code expects two CSV files for training and testing:

train.csv: Contains text (text data) and sentiment (positive, neutral, negative) columns.
test.csv: Same format as train.csv for evaluation.

For predictions, provide a CSV file with a PREDICT column containing text to classify.
Example CSV Format
text,sentiment
"This is a great movie!","positive"
"Not bad, but could be better.","neutral"
"Terrible experience.","negative"

Usage
Training the Model

Ensure train.csv and test.csv are in the specified directory 
Run the script:python script.py


The model trains for 100 epochs, saves the trained model to sentiment_lstm_model.pth, and evaluates on the test set.

Making Predictions

Create a CSV file (e.g., predict.csv) with a PREDICT column containing text to classify.
Run the script with the prediction file as an argument:python script.py predict.csv

The script outputs sentiment predictions (positive, neutral, negative) with confidence scores for each text.

