import argparse
import collections
import pickle
import time
from pathlib import Path

import numpy as np
import pyttsx3
import serial
from tensorflow.keras.models import load_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ML_MODEL_DIR = PROJECT_ROOT / "ml_model"
SEQUENCE_LENGTH = 50
NUM_FEATURES = 11
PREDICTION_THRESHOLD = 0.8
COOLDOWN_PERIOD = 2.0


def default_model_path():
    keras_path = ML_MODEL_DIR / "asl_lstm_model.keras"
    legacy_h5_path = ML_MODEL_DIR / "asl_lstm_model.h5"
    return legacy_h5_path if legacy_h5_path.exists() and not keras_path.exists() else keras_path


def speak(engine, text):
    """Speak text using the TTS engine."""
    print(f"Speaking: {text}")
    if engine is None:
        return

    engine.say(text)
    engine.runAndWait()


def parse_sensor_line(line):
    values = line.split(",")
    if len(values) != NUM_FEATURES:
        return None

    try:
        return [float(value) for value in values]
    except ValueError:
        return None


def load_artifacts(model_path, encoder_path, scaler_path):
    model_path = Path(model_path).expanduser()
    encoder_path = Path(encoder_path).expanduser()
    scaler_path = Path(scaler_path).expanduser() if scaler_path else None

    model = load_model(str(model_path))
    with encoder_path.open("rb") as f:
        label_encoder = pickle.load(f)

    scaler = None
    if scaler_path and scaler_path.exists():
        with scaler_path.open("rb") as f:
            scaler = pickle.load(f)
    elif scaler_path:
        print(f"No feature scaler found at {scaler_path}; using raw sensor values.")

    return model, label_encoder, scaler


def init_tts_engine():
    print("Initializing TTS engine...")
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 150)
        return engine
    except Exception as e:
        print(f"TTS unavailable: {e}")
        return None


def run_app(port, baudrate, model_path, encoder_path, scaler_path, threshold, cooldown):
    tts_engine = init_tts_engine()

    print("Loading model and label encoder...")
    try:
        model, label_encoder, scaler = load_artifacts(model_path, encoder_path, scaler_path)
    except Exception as e:
        print(f"Failed to load model, encoder, or scaler: {e}")
        print("Make sure you have trained the model first with ml_model/train.py.")
        return

    print(f"Connecting to glove at {port}...")
    try:
        ser = serial.Serial(port, baudrate, timeout=1)
        time.sleep(2)
    except serial.SerialException as e:
        print(f"Error opening serial port: {e}")
        return

    print("Listening for gestures... (Press Ctrl+C to exit)")

    sequence_buffer = collections.deque(maxlen=SEQUENCE_LENGTH)
    last_prediction_time = 0.0
    current_sentence = []

    try:
        ser.reset_input_buffer()
        while True:
            if ser.in_waiting <= 0:
                time.sleep(0.005)
                continue

            try:
                line = ser.readline().decode("utf-8").strip()
            except UnicodeDecodeError:
                continue

            sensor_values = parse_sensor_line(line)
            if sensor_values is None:
                continue

            sequence_buffer.append(sensor_values)
            if len(sequence_buffer) < SEQUENCE_LENGTH:
                continue

            current_time = time.monotonic()
            if current_time - last_prediction_time <= cooldown:
                continue

            input_data = np.array(sequence_buffer, dtype=np.float32)
            if scaler is not None:
                input_data = scaler.transform(input_data).astype(np.float32)
            input_data = np.expand_dims(input_data, axis=0)

            predictions = model.predict(input_data, verbose=0)
            predicted_class_index = int(np.argmax(predictions[0]))
            confidence = float(predictions[0][predicted_class_index])

            if confidence >= threshold:
                predicted_word = label_encoder.inverse_transform([predicted_class_index])[0]
                print(f"Detected: {predicted_word} (Confidence: {confidence:.2f})")

                if predicted_word.lower() == "clear":
                    current_sentence = []
                    print("Sentence cleared.")
                elif predicted_word.lower() == "speak":
                    if current_sentence:
                        speak(tts_engine, " ".join(current_sentence))
                        current_sentence = []
                else:
                    current_sentence.append(predicted_word)
                    print(f"Current Sentence: {' '.join(current_sentence)}")

                last_prediction_time = current_time
                sequence_buffer.clear()

    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        ser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ASL Glove Companion App")
    parser.add_argument("--port", type=str, required=True, help="Serial port (e.g., COM3 or /dev/ttyUSB0)")
    parser.add_argument("--baudrate", type=int, default=115200, help="Baud rate")
    parser.add_argument("--model", type=Path, default=default_model_path(), help="Path to trained model")
    parser.add_argument("--encoder", type=Path, default=ML_MODEL_DIR / "label_encoder.pkl", help="Path to label encoder")
    parser.add_argument("--scaler", type=Path, default=ML_MODEL_DIR / "scaler.pkl", help="Path to feature scaler")
    parser.add_argument("--threshold", type=float, default=PREDICTION_THRESHOLD, help="Minimum prediction confidence")
    parser.add_argument("--cooldown", type=float, default=COOLDOWN_PERIOD, help="Seconds to wait after each accepted prediction")

    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.cooldown < 0:
        parser.error("--cooldown must be 0 or greater")

    run_app(args.port, args.baudrate, args.model, args.encoder, args.scaler, args.threshold, args.cooldown)
