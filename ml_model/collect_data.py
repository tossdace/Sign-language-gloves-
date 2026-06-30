import argparse
import csv
import re
import time
from pathlib import Path

import serial


SENSOR_COLUMNS = [
    "FlexThumb",
    "FlexIndex",
    "FlexMiddle",
    "FlexRing",
    "FlexPinky",
    "AccelX",
    "AccelY",
    "AccelZ",
    "GyroX",
    "GyroY",
    "GyroZ",
]
NUM_FEATURES = len(SENSOR_COLUMNS)
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "dataset"


def sanitize_label(label):
    """Return a filesystem-safe gesture label."""
    clean_label = re.sub(r"[^A-Za-z0-9_-]+", "_", label.strip()).strip("_")
    if not clean_label:
        raise ValueError("Label must contain at least one letter or number.")
    return clean_label


def get_next_filename(data_dir, label):
    """Find the next available CSV filename for a gesture label."""
    data_path = Path(data_dir).expanduser()
    data_path.mkdir(parents=True, exist_ok=True)

    safe_label = sanitize_label(label)
    index = 0
    while True:
        filename = data_path / f"{safe_label}_{index}.csv"
        if not filename.exists():
            return filename
        index += 1


def parse_sensor_line(line):
    """Parse one comma-separated sensor row from the Arduino."""
    values = line.split(",")
    if len(values) != NUM_FEATURES:
        return None

    try:
        return [float(value) for value in values]
    except ValueError:
        return None


def collect_data(port, baudrate, label, duration, data_dir=DEFAULT_DATA_DIR):
    """Connect to the Arduino, record sensor data, and save it to CSV."""
    try:
        safe_label = sanitize_label(label)
    except ValueError as e:
        print(f"Invalid label: {e}")
        return

    print(f"Connecting to {port} at {baudrate} baud...")
    try:
        ser = serial.Serial(port, baudrate, timeout=1)
    except serial.SerialException as e:
        print(f"Error opening serial port: {e}")
        return

    try:
        time.sleep(2)  # Wait for the Arduino serial connection to settle.
        filename = get_next_filename(data_dir, safe_label)

        print(f"\n--- Get ready to perform the gesture for '{safe_label}' ---")
        for i in range(3, 0, -1):
            print(f"Starting in {i}...")
            time.sleep(1)

        print("Recording started!")
        data_buffer = []
        ser.reset_input_buffer()
        start_time = time.monotonic()

        while (time.monotonic() - start_time) < duration:
            try:
                if ser.in_waiting <= 0:
                    time.sleep(0.005)
                    continue

                line = ser.readline().decode("utf-8").strip()
            except UnicodeDecodeError:
                continue

            sensor_values = parse_sensor_line(line)
            if sensor_values is not None:
                data_buffer.append(sensor_values)
    finally:
        ser.close()

    print("Recording stopped.")
    if len(data_buffer) == 0:
        print("Error: No data recorded. Check your connection and try again.")
        return

    with filename.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(SENSOR_COLUMNS)
        writer.writerows(data_buffer)

    print(f"Saved {len(data_buffer)} samples to {filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect ASL Glove Data")
    parser.add_argument("--port", type=str, required=True, help="Serial port (e.g., COM3 or /dev/ttyUSB0)")
    parser.add_argument("--baudrate", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument("--label", type=str, required=True, help="The ASL word/gesture you are recording")
    parser.add_argument("--duration", type=float, default=2.0, help="Duration of the recording in seconds (default: 2.0)")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DATA_DIR, help=f"Directory to save the data (default: {DEFAULT_DATA_DIR})")

    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("--duration must be greater than 0")

    collect_data(args.port, args.baudrate, args.label, args.duration, args.dir)
