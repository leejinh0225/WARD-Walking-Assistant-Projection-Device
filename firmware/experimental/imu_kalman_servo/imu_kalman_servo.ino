#include <Wire.h>
#include <Servo.h>

const int buttonPin = 4; // 버튼이 연결된 핀 번호
int buttonState = 0;     // 버튼의 상태를 저장할 변수

Servo servo1;
Servo servo2;

#define mpu_add 0x68  // MPU6050 주소

class Kalman {
  public:
    double getKalman(double acc, double gyro, double dt) {
      angle += dt * (gyro - bias);

      P[0][0] += dt * (dt * P[1][1] - P[0][1] - P[1][0] + Q_angle);
      P[0][1] -= dt * P[1][1];
      P[1][0] -= dt * P[1][1];
      P[1][1] += Q_gyro * dt;

      double S = P[0][0] + R_measure;
      K[0] = P[0][0] / S;
      K[1] = P[1][0] / S;

      double y = acc - angle;
      angle += K[0] * y;
      bias += K[1] * y;

      double P_temp[2] = {P[0][0], P[0][1]};
      P[0][0] -= K[0] * P_temp[0];
      P[0][1] -= K[0] * P_temp[1];
      P[1][0] -= K[1] * P_temp[0];
      P[1][1] -= K[1] * P_temp[1];

      return angle;
    };

    void init(double angle, double gyro, double measure) {
      Q_angle = angle;
      Q_gyro = gyro;
      R_measure = measure;

      angle = 0;
      bias = 0;

      P[0][0] = 0;
      P[0][1] = 0;
      P[1][0] = 0;
      P[1][1] = 0;
    };

  private:
    double Q_angle, Q_gyro, R_measure;
    double angle, bias;
    double P[2][2], K[2];
};

Kalman kal;

long ac_x, ac_y, ac_z, gy_x, gy_y, gy_z;
double deg, dgy_y;
double dt;
uint32_t pasttime;
bool mpu_connected = false;
bool mpu_was_connected = false;

void setup() {
  Serial.begin(9600);
  Wire.begin();

  servo1.attach(5);
  servo2.attach(6);

  pinMode(buttonPin, INPUT_PULLUP);

  // MPU6050 초기화 시도
  initMPU6050();
}

void loop() {
  int pitch = 0;
  int servoAngle = 104;

  // 매 루프마다 MPU6050 연결 상태 확인
  checkMPU6050Connection();

  if (mpu_connected) {
    if (!mpu_was_connected) {  // 처음 연결될 때 초기화
      kal.init(0.001, 0.003, 0.03);  // 칼만 필터 초기화
      mpu_was_connected = true;
      pasttime = micros();  // 타이머 초기화
    }

    // MPU6050에서 데이터 읽기
    Wire.beginTransmission(mpu_add);
    Wire.write(0x3B);
    Wire.endTransmission(false);
    Wire.requestFrom(mpu_add, 6, true);
    ac_x = Wire.read() << 8 | Wire.read();
    ac_y = Wire.read() << 8 | Wire.read();
    ac_z = Wire.read() << 8 | Wire.read();

    Wire.beginTransmission(mpu_add);
    Wire.write(0x43);
    Wire.endTransmission(false);
    Wire.requestFrom(mpu_add, 6, true);
    gy_x = Wire.read() << 8 | Wire.read();
    gy_y = Wire.read() << 8 | Wire.read();
    gy_z = Wire.read() << 8 | Wire.read();

    deg = atan2(ac_x, ac_z) * 180 / PI;  // 가속도 데이터를 각도로 변환
    dgy_y = gy_y / 131.0;  // 자이로 출력 변환
    dt = (double)(micros() - pasttime) / 1000000;
    pasttime = micros();

    double val = kal.getKalman(deg, dgy_y, dt);  // 칼만 필터 적용
    pitch = val;

    // pitch 값을 0-180도의 서보 모터 각도로 변환
    servoAngle = map(pitch, 50, 66, 14, 94);
    if (servoAngle <= 104 || servoAngle >= 0){
      servo1.write(10 + servoAngle);
      servo2.write(180 - servoAngle);
    }
    else if (servoAngle >= 104){
      servo1.write(114);
      servo2.write(76);
    }
    else if (servoAngle <= 0){
      servo1.write(10);
      servo2.write(180);
    }

    // 각도를 출력합니다.
    Serial.print("Pitch: ");
    Serial.print(pitch);
    Serial.print(", Servo Angle: ");
    Serial.println(servoAngle);

  } else {
    // MPU6050이 연결되지 않았을 때 버튼을 통한 제어
    if (mpu_was_connected) {  // 연결이 끊긴 경우 상태 초기화
      mpu_was_connected = false;
      Serial.println("MPU6050 connection lost.");
    }

    buttonState = digitalRead(buttonPin);
    servoAngle = 104;
    if (buttonState == LOW) {
      servo1.write(10);
      servo2.write(180);
      pitch = 0;
    } else {
      servo1.write(10 + servoAngle);
      servo2.write(180 - servoAngle);
      pitch = 1;
    }

    // 각도를 출력합니다.
    Serial.print("Pitch: ");
    Serial.print(pitch);
    Serial.print(", Servo Angle: ");
    Serial.println(servoAngle);
  }

  delay(100);
}

void initMPU6050() {
  Wire.beginTransmission(mpu_add);
  if (Wire.endTransmission() == 0) {
    mpu_connected = true;
    Wire.beginTransmission(mpu_add);
    Wire.write(0x6B);
    Wire.write(0);
    Wire.endTransmission(true);
    Serial.println("MPU6050 connected.");
  } else {
    mpu_connected = false;
    Serial.println("MPU6050 not connected.");
  }
}

void checkMPU6050Connection() {
  Wire.beginTransmission(mpu_add);
  mpu_connected = (Wire.endTransmission() == 0);

  if (!mpu_connected && mpu_was_connected) {
    mpu_was_connected = false;
    Serial.println("MPU6050 disconnected.");
  } else if (mpu_connected && !mpu_was_connected) {
    Serial.println("MPU6050 reconnected.");
  }
}
