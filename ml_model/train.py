import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
import pickle

# Configuration
DATA_DIR = "dataset"
SEQUENCE_LENGTH = 50  # Number of timesteps per sequence
NUM_FEATURES = 11     # 5 flex + 3 accel + 3 gyro

def load_data(data_dir, sequence_length):
    """
    Loads CSV files from the data directory.
    Assumes files are named like 'hello_0.csv', 'world_1.csv'.
    """
    X = []
    y = []
    
    if not os.path.exists(data_dir):
        print(f"Directory {data_dir} not found. Please collect data first.")
        return np.array(X), np.array(y), None

    files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    
    if len(files) == 0:
        print("No CSV files found in the dataset directory.")
        return np.array(X), np.array(y), None
        
    for file in files:
        label = file.split('_')[0] # Extract label from filename
        filepath = os.path.join(data_dir, file)
        
        try:
            df = pd.read_csv(filepath)
            data = df.values
            
            # Ensure the sequence is exactly SEQUENCE_LENGTH
            if len(data) >= sequence_length:
                # Take the first `sequence_length` frames
                data = data[:sequence_length, :]
            else:
                # Pad with zeros if too short
                padding = np.zeros((sequence_length - len(data), NUM_FEATURES))
                data = np.vstack((data, padding))
                
            X.append(data)
            y.append(label)
        except Exception as e:
            print(f"Error reading {file}: {e}")
            
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    y_categorical = to_categorical(y_encoded)
    
    return np.array(X), y_categorical, label_encoder

def build_model(input_shape, num_classes):
    """Builds the LSTM model."""
    model = Sequential()
    model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=input_shape))
    model.add(Dropout(0.2))
    model.add(LSTM(128, return_sequences=False, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(num_classes, activation='softmax'))
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

if __name__ == "__main__":
    print("Loading data...")
    X, y, label_encoder = load_data(DATA_DIR, SEQUENCE_LENGTH)
    
    if len(X) == 0:
        print("Exiting due to empty dataset.")
        exit(1)
        
    print(f"Data loaded. Shape of X: {X.shape}, Shape of y: {y.shape}")
    
    # Save the label encoder for use during inference
    with open('label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
        
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    num_classes = y.shape[1]
    model = build_model((SEQUENCE_LENGTH, NUM_FEATURES), num_classes)
    model.summary()
    
    print("Training model...")
    # Using a small number of epochs by default. Increase this for real training.
    history = model.fit(X_train, y_train, epochs=50, batch_size=16, validation_data=(X_test, y_test))
    
    print("Evaluating model...")
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")
    
    print("Saving model...")
    model.save('asl_lstm_model.h5')
    print("Model saved to asl_lstm_model.h5")
