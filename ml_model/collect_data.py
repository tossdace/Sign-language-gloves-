import serial
import time
import os
import csv
import argparse

def get_next_filename(data_dir, label):
    """Finds the next available filename for a given label."""
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        
    index = 0
    while True:
        filename = os.path.join(data_dir, f"{label}_{index}.csv")
        if not os.path.exists(filename):
            return filename
        index += 1

def collect_data(port, baudrate, label, duration, data_dir="dataset"):
    """Connects to the Arduino, records data for a specified duration, and saves to CSV."""
    
    print(f"Connecting to {port} at {baudrate} baud...")
    try:
        ser = serial.Serial(port, baudrate, timeout=1)
        time.sleep(2) # Wait for connection to establish
    except serial.SerialException as e:
        print(f"Error opening serial port: {e}")
        return

    filename = get_next_filename(data_dir, label)
    
    print(f"\n--- Get ready to perform the gesture for '{label}' ---")
    for i in range(3, 0, -1):
        print(f"Starting in {i}...")
        time.sleep(1)
        
    print("Recording started!")
    start_time = time.time()
    
    data_buffer = []
    
    # Flush input to avoid reading old data
    ser.reset_input_buffer()
    
    while (time.time() - start_time) < duration:
        try:
            if ser.in_waiting > 0:
                line = ser.readline().decode('utf-8').strip()
                if line:
                    # Validate that we have the right number of columns (5 flex + 3 accel + 3 gyro = 11)
                    values = line.split(',')
                    if len(values) == 11:
                        data_buffer.append(values)
        except UnicodeDecodeError:
            pass # Ignore corrupted lines
            
    print("Recording stopped.")
    ser.close()
    
    if len(data_buffer) == 0:
        print("Error: No data recorded. Check your connection and try again.")
        return

    # Save to CSV
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["FlexThumb", "FlexIndex", "FlexMiddle", "FlexRing", "FlexPinky", 
                         "AccelX", "AccelY", "AccelZ", "GyroX", "GyroY", "GyroZ"])
        writer.writerows(data_buffer)
        
    print(f"Saved {len(data_buffer)} samples to {filename}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect ASL Glove Data")
    parser.add_argument("--port", type=str, required=True, help="Serial port (e.g., COM3 or /dev/ttyUSB0)")
    parser.add_argument("--baudrate", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument("--label", type=str, required=True, help="The ASL word/gesture you are recording")
    parser.add_argument("--duration", type=float, default=2.0, help="Duration of the recording in seconds (default: 2.0)")
    parser.add_argument("--dir", type=str, default="dataset", help="Directory to save the data (default: dataset)")
    
    args = parser.parse_args()
    
    collect_data(args.port, args.baudrate, args.label, args.duration, args.dir)
