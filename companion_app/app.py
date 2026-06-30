import serial
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import pickle
import pyttsx3
import argparse
import collections

# Configuration
SEQUENCE_LENGTH = 50
NUM_FEATURES = 11
PREDICTION_THRESHOLD = 0.8  # Confidence threshold for a valid prediction
COOLDOWN_PERIOD = 2.0       # Seconds to wait after predicting a word before predicting again

def speak(engine, text):
    """Speaks the given text using the TTS engine."""
    print(f"Speaking: {text}")
    engine.say(text)
    engine.runAndWait()

def run_app(port, baudrate, model_path, encoder_path):
    print("Initializing TTS engine...")
    tts_engine = pyttsx3.init()
    tts_engine.setProperty('rate', 150) # Speed of speech
    
    print("Loading model and label encoder...")
    try:
        model = load_model(model_path)
        with open(encoder_path, 'rb') as f:
            label_encoder = pickle.load(f)
    except Exception as e:
        print(f"Failed to load model or encoder: {e}")
        print("Make sure you have trained the model first.")
        return

    print(f"Connecting to glove at {port}...")
    try:
        ser = serial.Serial(port, baudrate, timeout=1)
        time.sleep(2) # Wait for connection
    except serial.SerialException as e:
        print(f"Error opening serial port: {e}")
        return

    print("Listening for gestures... (Press Ctrl+C to exit)")
    
    # We maintain a sliding window of the most recent SEQUENCE_LENGTH readings
    sequence_buffer = collections.deque(maxlen=SEQUENCE_LENGTH)
    
    last_prediction_time = 0
    current_sentence = []

    ser.reset_input_buffer()

    try:
        while True:
            if ser.in_waiting > 0:
                line = ser.readline().decode('utf-8').strip()
                if line:
                    values = line.split(',')
                    if len(values) == NUM_FEATURES:
                        try:
                            # Convert string values to floats
                            numeric_values = [float(v) for v in values]
                            sequence_buffer.append(numeric_values)
                        except ValueError:
                            continue # Skip bad data
                            
                # Check if we have enough data to make a prediction
                if len(sequence_buffer) == SEQUENCE_LENGTH:
                    current_time = time.time()
                    
                    # Only predict if we are past the cooldown period
                    if current_time - last_prediction_time > COOLDOWN_PERIOD:
                        # Prepare data for prediction
                        input_data = np.array(sequence_buffer)
                        input_data = np.expand_dims(input_data, axis=0) # Add batch dimension
                        
                        # Make prediction
                        predictions = model.predict(input_data, verbose=0)
                        predicted_class_index = np.argmax(predictions[0])
                        confidence = predictions[0][predicted_class_index]
                        
                        if confidence > PREDICTION_THRESHOLD:
                            predicted_word = label_encoder.inverse_transform([predicted_class_index])[0]
                            print(f"Detected: {predicted_word} (Confidence: {confidence:.2f})")
                            
                            # Handle special commands (e.g., clearing the sentence or speaking it)
                            if predicted_word.lower() == 'clear':
                                current_sentence = []
                                print("Sentence cleared.")
                            elif predicted_word.lower() == 'speak':
                                if current_sentence:
                                    full_text = " ".join(current_sentence)
                                    speak(tts_engine, full_text)
                                    current_sentence = [] # Clear after speaking
                            else:
                                current_sentence.append(predicted_word)
                                print(f"Current Sentence: {' '.join(current_sentence)}")
                                
                            last_prediction_time = current_time
                            # Clear buffer to avoid multiple predictions for the same gesture movement
                            sequence_buffer.clear()
                            
    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        ser.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ASL Glove Companion App")
    parser.add_argument("--port", type=str, required=True, help="Serial port (e.g., COM3 or /dev/ttyUSB0)")
    parser.add_argument("--baudrate", type=int, default=115200, help="Baud rate")
    parser.add_argument("--model", type=str, default="../ml_model/asl_lstm_model.h5", help="Path to trained model")
    parser.add_argument("--encoder", type=str, default="../ml_model/label_encoder.pkl", help="Path to label encoder")
    
    args = parser.parse_args()
    
    run_app(args.port, args.baudrate, args.model, args.encoder)
