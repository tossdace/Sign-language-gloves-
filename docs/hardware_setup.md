# Hardware Setup Guide

To build the ASL Smart Glove, you will need the following components and properly wire them to your microcontroller.

## Components Needed
1. **Microcontroller**: Arduino Nano, Uno, or compatible board (e.g., ESP32 for wireless capability).
2. **Flex Sensors**: 5x Flex Sensors (one for each finger). These change resistance based on how much they are bent.
3. **IMU**: 1x MPU6050 (or similar 6-axis accelerometer + gyroscope) to track the orientation and movement of the hand.
4. **Resistors**: 5x 10kΩ resistors for creating voltage dividers with the flex sensors.
5. **Glove**: A comfortable, tight-fitting glove (e.g., a golf or cycling glove).
6. **Wires/Thread**: Conductive thread or flexible silicone wire to connect sensors.
7. **Breadboard/Perfboard**: For prototyping or soldering the final circuit.

## Wiring Instructions

### 1. Flex Sensors (Analog Inputs)
Each flex sensor requires a voltage divider circuit to measure the change in resistance.
- Connect one pin of the flex sensor to `5V` (or `3.3V` depending on your board).
- Connect the other pin to an Analog Input pin (e.g., `A0`), AND also connect this pin to `GND` through a `10kΩ` pull-down resistor.
- Repeat this for all 5 fingers.
  - Thumb -> `A0`
  - Index -> `A1`
  - Middle -> `A2`
  - Ring -> `A3`
  - Pinky -> `A4`

### 2. MPU6050 IMU (I2C)
The MPU6050 communicates via the I2C protocol.
- `VCC` -> `5V` (or `3.3V` if required by the breakout board)
- `GND` -> `GND`
- `SDA` -> `A4` (Arduino Uno/Nano) or the dedicated SDA pin.
- `SCL` -> `A5` (Arduino Uno/Nano) or the dedicated SCL pin.
*(Note: If using A4/A5 for I2C, you'll need to shift the flex sensor pins if you are using an Uno/Nano. An Arduino Mega or a board with separate I2C pins is recommended if you need 5 analog inputs and I2C simultaneously. For Uno/Nano, you can use A0, A1, A2, A3 for 4 fingers, and A6/A7 if available, or multiplex.)*

For the purpose of this project's default firmware, we assume:
- Thumb: A0
- Index: A1
- Middle: A2
- Ring: A3
- Pinky: A6 (or another available analog pin not conflicting with I2C)
- MPU SDA: A4
- MPU SCL: A5

### 3. Assembly Tips
- Secure the MPU6050 to the back of the hand (the dorsal side of the glove).
- Sew or glue the flex sensors along the back of each finger. Ensure they bend naturally with the finger joints.
- Use flexible wiring to prevent the wires from snapping during movement.
