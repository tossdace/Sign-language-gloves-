# ASL Smart Glove Project

This project provides a complete software and hardware framework for a smart glove that can translate American Sign Language (ASL) into spoken English in real-time. 

## Project Structure
- `arduino_firmware/`: Contains the C++ code to read sensor data (Flex sensors, IMU) from the glove and transmit it via Serial.
- `docs/`: Hardware setup and wiring instructions.
- `ml_model/`: Python scripts for collecting gesture data and training an LSTM neural network to recognize ASL gestures.
- `companion_app/`: A Python application that reads live Serial data, runs the trained model for inference, and uses text-to-speech (TTS) to vocalize the translated words into full conversations.

## Workflow
1. **Hardware Assembly**: Follow `docs/hardware_setup.md` to build the glove using an Arduino, flex sensors, and an IMU.
2. **Flash Firmware**: Upload `arduino_firmware/arduino_firmware.ino` to the Arduino.
3. **Data Collection**: Use `ml_model/collect_data.py` to record a dataset of gestures.
4. **Model Training**: Use `ml_model/train.py` to train the LSTM model on the collected data.
5. **Real-time Translation**: Run `companion_app/app.py` to perform live translation and TTS.
