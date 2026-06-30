import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "dataset"
DEFAULT_MODEL_PATH = BASE_DIR / "asl_lstm_model.keras"
DEFAULT_ENCODER_PATH = BASE_DIR / "label_encoder.pkl"
DEFAULT_SCALER_PATH = BASE_DIR / "scaler.pkl"
SEQUENCE_LENGTH = 50
NUM_FEATURES = 11


def label_from_filename(path):
    """Extract the gesture label from files named like hello_0.csv."""
    stem = path.stem
    label, _, suffix = stem.rpartition("_")
    return label if suffix.isdigit() and label else stem


def fit_sequence_length(data, sequence_length, num_features):
    """Trim or zero-pad one recording to the model sequence length."""
    if len(data) >= sequence_length:
        return data[:sequence_length, :]

    padding = np.zeros((sequence_length - len(data), num_features), dtype=np.float32)
    return np.vstack((data, padding))


def load_data(data_dir, sequence_length, num_features=NUM_FEATURES):
    """Load gesture CSV files and return model-ready sequences and labels."""
    X = []
    labels = []
    data_path = Path(data_dir).expanduser()

    if not data_path.exists():
        print(f"Directory {data_dir} not found. Please collect data first.")
        return np.array(X), np.array(labels), None, np.array([])

    files = sorted(data_path.glob("*.csv"))
    if len(files) == 0:
        print("No CSV files found in the dataset directory.")
        return np.array(X), np.array(labels), None, np.array([])

    for file in files:
        try:
            df = pd.read_csv(file)
            if df.shape[1] != num_features:
                print(f"Skipping {file.name}: expected {num_features} columns, found {df.shape[1]}.")
                continue

            numeric_df = df.apply(pd.to_numeric, errors="coerce")
            if numeric_df.isnull().values.any():
                print(f"Skipping {file.name}: contains non-numeric sensor values.")
                continue

            data = numeric_df.to_numpy(dtype=np.float32)
            data = fit_sequence_length(data, sequence_length, num_features)
            X.append(data)
            labels.append(label_from_filename(file))
        except Exception as e:
            print(f"Error reading {file.name}: {e}")

    if not X:
        return np.array(X), np.array(labels), None, np.array([])

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(labels)
    y_categorical = to_categorical(y_encoded)

    return np.array(X, dtype=np.float32), y_categorical, label_encoder, y_encoded


def scale_sequences(X, scaler=None):
    """Scale features across all timesteps while preserving sequence shape."""
    original_shape = X.shape
    flattened = X.reshape(-1, original_shape[-1])

    if scaler is None:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(flattened)
    else:
        scaled = scaler.transform(flattened)

    return scaled.reshape(original_shape).astype(np.float32), scaler


def save_pickle(path, value):
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(value, f)


def split_dataset(X, y, y_encoded, test_size):
    class_counts = np.bincount(y_encoded)
    can_stratify = class_counts.min() >= 2 and int(round(len(X) * test_size)) >= len(class_counts)
    stratify = y_encoded if can_stratify else None

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=stratify,
    )


def build_model(input_shape, num_classes):
    """Build the LSTM gesture classifier."""
    model = Sequential(
        [
            Input(shape=input_shape),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(128),
            Dropout(0.2),
            Dense(64, activation="relu"),
            Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Train the ASL glove gesture model")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help=f"Dataset directory (default: {DEFAULT_DATA_DIR})")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help=f"Output model path (default: {DEFAULT_MODEL_PATH})")
    parser.add_argument("--encoder", type=Path, default=DEFAULT_ENCODER_PATH, help=f"Output label encoder path (default: {DEFAULT_ENCODER_PATH})")
    parser.add_argument("--scaler", type=Path, default=DEFAULT_SCALER_PATH, help=f"Output feature scaler path (default: {DEFAULT_SCALER_PATH})")
    parser.add_argument("--sequence-length", type=int, default=SEQUENCE_LENGTH, help=f"Frames per sample (default: {SEQUENCE_LENGTH})")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum training epochs (default: 50)")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size (default: 16)")
    parser.add_argument("--test-size", type=float, default=0.2, help="Validation split ratio (default: 0.2)")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.sequence_length <= 0:
        raise SystemExit("--sequence-length must be greater than 0")
    if args.epochs <= 0:
        raise SystemExit("--epochs must be greater than 0")
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be greater than 0")
    if not 0 < args.test_size < 1:
        raise SystemExit("--test-size must be between 0 and 1")

    print("Loading data...")
    X, y, label_encoder, y_encoded = load_data(args.data_dir, args.sequence_length)

    if len(X) == 0:
        raise SystemExit("Exiting due to empty dataset.")

    num_classes = y.shape[1]
    if num_classes < 2:
        raise SystemExit("At least two gesture labels are required to train a classifier.")

    print(f"Data loaded. Shape of X: {X.shape}, Shape of y: {y.shape}")
    print(f"Labels: {', '.join(label_encoder.classes_)}")

    X, scaler = scale_sequences(X)
    save_pickle(args.encoder, label_encoder)
    save_pickle(args.scaler, scaler)

    X_train, X_test, y_train, y_test = split_dataset(X, y, y_encoded, args.test_size)

    model = build_model((args.sequence_length, NUM_FEATURES), num_classes)
    model.summary()

    print("Training model...")
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
    )
    model.fit(
        X_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(X_test, y_test),
        callbacks=[early_stop],
    )

    print("Evaluating model...")
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")

    print("Saving model...")
    args.model.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model)
    print(f"Model saved to {args.model}")
    print(f"Label encoder saved to {args.encoder}")
    print(f"Feature scaler saved to {args.scaler}")


if __name__ == "__main__":
    main()
