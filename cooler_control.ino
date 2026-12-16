// 智慧均溫保冷箱:依上下溫差控制風扇 + EEPROM 記錄 8 小時數據
// 接線:DS18B20 資料線 D2(4.7kΩ 上拉)、MOSFET Gate 經 220Ω 接 D9
#include <OneWire.h>
#include <DallasTemperature.h>
#include <EEPROM.h>

// ===== 腳位 =====
const int ONE_WIRE_PIN = 2;   // DS18B20 資料線
const int FAN_PIN      = 9;   // MOSFET Gate(PWM)
const int DUMP_PIN     = 4;   // 開機時接 GND:倒出資料
const int NEW_PIN      = 5;   // 開機時接 GND:清除舊資料、開始新一輪(開始後拔掉)
const int NOFAN_PIN    = 6;   // 接 GND:對照組,風扇不轉只記錄(整輪都接著)

// ===== 探頭位址 =====
DeviceAddress topAddr    = {0x28, 0x2E, 0xD1, 0x48, 0x74, 0x25, 0x0B, 0xBB};
DeviceAddress bottomAddr = {0x28, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}; // TODO:填入下探頭位址

// ===== 校正值(冰水測試後填入:讀值 + 校正值 = 實際溫度)=====
const float TOP_OFFSET    = 0.0;
const float BOTTOM_OFFSET = 0.0;

// ===== 控制參數(依上下溫差)=====
const float DIFF_HIGH = 1.5;  // 溫差 > 1.5°C:全速
const float DIFF_LOW  = 0.5;  // 溫差 > 0.5°C:低速;以下停止
const int   PWM_FULL  = 255;
const int   PWM_LOW   = 90;   // 實測後改成風扇能穩定轉動的最小值

// ===== 記錄參數 =====
const unsigned long CTRL_MS = 2000UL;    // 每 2 秒控制一次
const unsigned long LOG_MS  = 300000UL;  // 每 5 分鐘記一筆(8 小時 96 筆)
const int ADDR_COUNT = 0;   // 筆數,2 bytes
const int ADDR_MODE  = 2;   // 模式,1 byte
const int ADDR_DATA  = 3;   // 資料起點
struct Rec { int16_t top; int16_t bottom; uint8_t pwm; };
const int MAX_REC = (1024 - ADDR_DATA) / sizeof(Rec);  // 約 204 筆

OneWire oneWire(ONE_WIRE_PIN);
DallasTemperature sensors(&oneWire);

uint16_t count = 0;
bool noFan = false;
int pwm = 0;
float tTop = 0, tBottom = 0;
unsigned long lastCtrl = 0, lastLog = 0;

void printRow(unsigned long minute, float a, float b, int p) {
  Serial.print(minute); Serial.print(",");
  Serial.print(a);      Serial.print(",");
  Serial.print(b);      Serial.print(",");
  Serial.print(abs(a - b)); Serial.print(",");
  Serial.println(p);
}

void dumpData() {
  uint8_t mode = EEPROM.read(ADDR_MODE);
  Serial.print("mode,");
  Serial.println(mode == 1 ? "control(no fan)" : "PWM");
  Serial.println("min,top,bottom,diff,pwm");
  for (uint16_t i = 0; i < count; i++) {
    Rec r;
    EEPROM.get(ADDR_DATA + i * sizeof(Rec), r);
    printRow((i + 1) * (LOG_MS / 60000UL), r.top / 100.0, r.bottom / 100.0, r.pwm);
  }
  Serial.println("done");
}

void setup() {
  Serial.begin(9600);
  pinMode(FAN_PIN, OUTPUT);
  analogWrite(FAN_PIN, 0);
  pinMode(DUMP_PIN, INPUT_PULLUP);
  pinMode(NEW_PIN, INPUT_PULLUP);
  pinMode(NOFAN_PIN, INPUT_PULLUP);
  sensors.begin();

  EEPROM.get(ADDR_COUNT, count);
  if (count > MAX_REC) count = 0;          // 全新 EEPROM 讀到 0xFFFF

  if (digitalRead(DUMP_PIN) == LOW) {      // 倒出資料後停住
    dumpData();
    while (true) {}
  }

  noFan = (digitalRead(NOFAN_PIN) == LOW);
  if (digitalRead(NEW_PIN) == LOW) {       // 新的一輪
    count = 0;
    EEPROM.put(ADDR_COUNT, count);
    EEPROM.update(ADDR_MODE, noFan ? 1 : 0);
  }
  // 兩條都沒接:接續記錄(中途斷電重開不會洗掉資料)
}

void loop() {
  unsigned long now = millis();

  // ---- 每 2 秒:量溫 + 控制風扇 ----
  if (now - lastCtrl >= CTRL_MS) {
    lastCtrl = now;
    sensors.requestTemperatures();
    float a = sensors.getTempC(topAddr);
    float b = sensors.getTempC(bottomAddr);
    bool ok = (a > -100) && (b > -100);    // -127 代表探頭沒接好或位址錯
    if (ok) {
      tTop    = a + TOP_OFFSET;
      tBottom = b + BOTTOM_OFFSET;
    }

    int target;
    if (noFan)       target = 0;
    else if (!ok)    target = PWM_LOW;     // 探頭異常時保持低速攪拌
    else {
      float diff = abs(tTop - tBottom);
      if (diff > DIFF_HIGH)      target = PWM_FULL;
      else if (diff > DIFF_LOW)  target = PWM_LOW;
      else                       target = 0;
    }

    if (pwm == 0 && target > 0 && target < PWM_FULL) {
      analogWrite(FAN_PIN, PWM_FULL);      // 低速啟動前先全速推一下,避免轉不起來
      delay(300);
    }
    pwm = target;
    analogWrite(FAN_PIN, pwm);
  }

  // ---- 每 5 分鐘:存一筆到 EEPROM ----
  if (now - lastLog >= LOG_MS && count < MAX_REC) {
    lastLog = now;
    Rec r = { (int16_t)(tTop * 100), (int16_t)(tBottom * 100), (uint8_t)pwm };
    EEPROM.put(ADDR_DATA + count * sizeof(Rec), r);
    count++;
    EEPROM.put(ADDR_COUNT, count);
    printRow(count * (LOG_MS / 60000UL), tTop, tBottom, pwm);  // 有接 USB 時同步顯示
  }
}
