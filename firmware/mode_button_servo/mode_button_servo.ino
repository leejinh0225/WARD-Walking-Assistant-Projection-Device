#include <Wire.h>
#include <Servo.h>

const int buttonPin = 4; // 버튼이 연결된 핀 번호
int buttonState = 0;     // 버튼의 상태를 저장할 변수

Servo servo1;
Servo servo2;

void setup() {
  Serial.begin(9600);
  Wire.begin();

  // 서보 모터 초기화
  servo1.attach(5);
  servo2.attach(6);

  pinMode(buttonPin, INPUT_PULLUP);
}

void loop() {
  buttonState = digitalRead(buttonPin); // 버튼의 상태를 읽어옴

  int servoAngle = 104;
  int pitch = 0;

  if (buttonState == LOW){
    servo1.write(10);
    servo2.write(180);
    pitch = 0;
  }
  else{
    servo1.write(10 + servoAngle);
    servo2.write(180 - servoAngle);
    pitch = 1;
  }

  
  // 각도를 출력합니다.
  Serial.print("Pitch: ");
  Serial.print(pitch);
  Serial.print(", Servo Angle: ");
  Serial.println(servoAngle);
  
  delay(100);
}
