// 智慧均溫保冷箱:依上下溫差控制風扇 + EEPROM 記錄 6 小時數據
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
const unsigned long LOG_MS  = 300000UL;  // 每 5 分鐘記一筆
const int ADDR_COUNT = 0;   // 筆數,2 bytes
const int ADDR_MODE  = 2;   // 模式,1 byte
const int ADDR_DATA  = 3;   // 資料起點
struct Rec { int16_t top; int16_t bottom; uint8_t pwm; };  // 溫度存 °C × 100
const int MAX_REC = 73;     // 正式實驗 6 小時:第 0、5、10…360 分鐘共 73 筆,記滿就不再記(風扇照常控制)

// 異常標記:探頭讀到 -127(沒接好或位址錯)時,那支探頭這一筆存 -12700,不存舊溫度或 0。
// 倒出時該欄顯示 -127.00、溫差欄顯示 ERR;算平均或畫圖前要先剔除這些筆。
const int16_t ERR_RAW = -12700;

OneWire oneWire(ONE_WIRE_PIN);
DallasTemperature sensors(&oneWire);

uint16_t count = 0;
bool noFan = false;
int pwm = 0;
float tTop = 0, tBottom = 0;
bool topOk = false, bottomOk = false;   // 最近一次讀值是否有效
unsigned long lastCtrl = 0, lastLog = 0;

// 第 i 筆(從 0 起算)印成一行:min,top,bottom,diff,pwm
void printRow(uint16_t i, const Rec &r) {
  Serial.print(i * LOG_MS / 60000UL); Serial.print(",");
  Serial.print(r.top / 100.0);        Serial.print(",");
  Serial.print(r.bottom / 100.0);     Serial.print(",");
  if (r.top == ERR_RAW || r.bottom == ERR_RAW) Serial.print("ERR");
  else Serial.print(abs(r.top - r.bottom) / 100.0);
  Serial.print(",");
  Serial.println(r.pwm);
}

// 把最近一次讀值存成下一筆;異常的探頭存 ERR_RAW
void saveRecord() {
  Rec r;
  r.top    = topOk    ? (int16_t)(tTop * 100)    : ERR_RAW;
  r.bottom = bottomOk ? (int16_t)(tBottom * 100) : ERR_RAW;
  r.pwm    = (uint8_t)pwm;
  EEPROM.put(ADDR_DATA + count * sizeof(Rec), r);
  printRow(count, r);                      // 有接 USB 時同步顯示
  count++;
  EEPROM.put(ADDR_COUNT, count);
}

void dumpData() {
  uint8_t mode = EEPROM.read(ADDR_MODE);
  Serial.print("mode,");
  Serial.println(mode == 1 ? "control(no fan)" : "PWM");
  Serial.println("min,top,bottom,diff,pwm");
  for (uint16_t i = 0; i < count; i++) {
    Rec r;
    EEPROM.get(ADDR_DATA + i * sizeof(Rec), r);
    printRow(i, r);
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
    topOk    = (a > -100);                 // -127 代表探頭沒接好或位址錯
    bottomOk = (b > -100);
    bool ok = topOk && bottomOk;
    if (topOk)    tTop    = a + TOP_OFFSET;
    if (bottomOk) tBottom = b + BOTTOM_OFFSET;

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

    // 新一輪的第 0 分鐘:第一次兩支探頭都讀到有效溫度時,立即存第一筆並開始計時
    if (count == 0) {
      if (ok) {
        saveRecord();
        lastLog = now;
      } else {                             // 還沒開始記錄;顯示 -127 的就是沒讀到的那支
        Serial.print("wait,"); Serial.print(a);
        Serial.print(",");     Serial.println(b);
      }
    }
  }

  // ---- 之後每 5 分鐘:存一筆到 EEPROM ----
  if (count > 0 && count < MAX_REC && now - lastLog >= LOG_MS) {
    lastLog += LOG_MS;
    saveRecord();
  }
}
