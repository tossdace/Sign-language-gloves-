#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>

Adafruit_MPU6050 mpu;

// Analog pins for the flex sensors
// Pinky defaults to A6 because A4 and A5 are used for I2C (SDA, SCL).
// If your board does not expose A6, move pinkyPin to another free analog pin.
const int thumbPin = A0;
const int indexPin = A1;
const int middlePin = A2;
const int ringPin = A3;
const int pinkyPin = A6;

void setup() {
  Serial.begin(115200);
  while (!Serial)
    delay(10); // will pause Zero, Leonardo, etc until serial console opens

  // Initialize MPU6050
  if (!mpu.begin()) {
    Serial.println("Failed to find MPU6050 chip");
    while (1) {
      delay(10);
    }
  }

  // Setup MPU6050 ranges
  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);

  delay(100);
}

void loop() {
  /* Get new sensor events with the readings */
  sensors_event_t a, g, temp;
  mpu.getEvent(&a, &g, &temp);

  // Read the analog values from the flex sensors
  int thumbVal = analogRead(thumbPin);
  int indexVal = analogRead(indexPin);
  int middleVal = analogRead(middlePin);
  int ringVal = analogRead(ringPin);
  int pinkyVal = analogRead(pinkyPin);

  // Print out the values in a structured CSV format
  // Format: FlexThumb,FlexIndex,FlexMiddle,FlexRing,FlexPinky,AccelX,AccelY,AccelZ,GyroX,GyroY,GyroZ
  
  // Flex Sensors
  Serial.print(thumbVal);
  Serial.print(",");
  Serial.print(indexVal);
  Serial.print(",");
  Serial.print(middleVal);
  Serial.print(",");
  Serial.print(ringVal);
  Serial.print(",");
  Serial.print(pinkyVal);
  Serial.print(",");

  // Accelerometer
  Serial.print(a.acceleration.x);
  Serial.print(",");
  Serial.print(a.acceleration.y);
  Serial.print(",");
  Serial.print(a.acceleration.z);
  Serial.print(",");

  // Gyroscope
  Serial.print(g.gyro.x);
  Serial.print(",");
  Serial.print(g.gyro.y);
  Serial.print(",");
  Serial.println(g.gyro.z);

  // Short delay to keep the data rate manageable (e.g., 50Hz = 20ms)
  delay(20);
}
