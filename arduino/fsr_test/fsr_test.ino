/*
  Banco SIOdream: lectura FSR + deteccion de molde + PT100 + Thinex (vulcanizacion).

  Deteccion de molde:
  - Chip LM393 (comparador) que replica el sensor capacitivo de contacto.
  - Cableado: VCC -> 5V, GND -> GND, salida digital DO -> D2.
  - La mayoria de modulos LM393 tienen salida open-collector y ponen DO a LOW
    cuando se dispara la deteccion (y encienden su LED de a bordo).

  PT100 (temperatura de inyeccion):
  - Modulo MAX31865 por SPI hardware.
  - Cableado segun informe:
    CLK -> D13, SDO -> D12, SDI -> D11, CS -> D10.
  - Sonda PT100 de 2 hilos.

  Thinex (temperatura de vulcanizacion):
  - Sensor de temperatura impreso, resistivo, de muy baja sensibilidad
    (~6 ohm/C), por lo que un divisor de tension simple no da resolucion
    suficiente para el control.
  - Se acondiciona con un puente de Wheatstone + MCP6002 (doble operacional):
    el brazo sensor es un divisor R_fixed (4k7) + Thinex y el brazo de
    referencia un trimmer; un operacional actua como seguidor de la
    referencia y el otro como amplificador de diferencia (G = 300k/10k = 30).
    La salida del amplificador (pin 1) -> A1.
  - El firmware solo hace analogRead(A1); el backend convierte el raw ADC a
    temperatura con una tabla de calibracion multipunto (no entrega grados
    por si solo).

  Requiere instalar en Arduino IDE:
  - Adafruit MAX31865 library
  - Adafruit BusIO
*/

#include <Adafruit_MAX31865.h>

const int FSR_PIN = A0;
const int THINEX_PIN = A1;
const int MOLD_SENSOR_PIN = 2;
const int PT100_CS_PIN = 10;

// Nivel logico de la salida DO del LM393 que indica MOLDE DETECTADO.
// Por defecto LOW: el comparador conduce a masa al dispararse (caso habitual).
// Si tu modulo lee invertido (detecta al retirar el molde), cambialo a HIGH.
const int MOLD_DETECTED_LEVEL = LOW;

const float VCC = 5.0;
const int ADC_MAX = 1023;
const unsigned long SERIAL_BAUDRATE = 115200;
const unsigned long SAMPLE_INTERVAL_MS = 20;
const unsigned long AVERAGE_WINDOW_MS = 250;

const float PT100_RNOMINAL = 100.0;
const float PT100_RREF = 430.0;

Adafruit_MAX31865 pt100 = Adafruit_MAX31865(PT100_CS_PIN);

void setup() {
  Serial.begin(SERIAL_BAUDRATE);
  while (!Serial) {
    ; // Wait for native USB boards. Safe on Uno/Nano too.
  }

  // INPUT_PULLUP garantiza un HIGH definido en reposo para la salida
  // open-collector del LM393 (por si el modulo no trae pull-up propio).
  pinMode(MOLD_SENSOR_PIN, INPUT_PULLUP);

  pt100.begin(MAX31865_2WIRE);
}

void loop() {
  unsigned long startTime = millis();
  unsigned long sampleCount = 0;
  unsigned long rawSum = 0;
  unsigned long thinexSum = 0;
  int rawMin = ADC_MAX;
  int rawMax = 0;

  while (millis() - startTime < AVERAGE_WINDOW_MS) {
    int raw = analogRead(FSR_PIN);
    rawSum += raw;
    thinexSum += analogRead(THINEX_PIN);
    sampleCount++;

    if (raw < rawMin) {
      rawMin = raw;
    }
    if (raw > rawMax) {
      rawMax = raw;
    }

    delay(SAMPLE_INTERVAL_MS);
  }

  float avgRaw = rawSum / (float)sampleCount;
  float avgVoltage = avgRaw * (VCC / ADC_MAX);
  float avgThinex = thinexSum / (float)sampleCount;
  float thinexVoltage = avgThinex * (VCC / ADC_MAX);
  int moldRaw = digitalRead(MOLD_SENSOR_PIN);
  int moldDetected = (moldRaw == MOLD_DETECTED_LEVEL) ? 1 : 0;
  float temperature = pt100.temperature(PT100_RNOMINAL, PT100_RREF);
  uint8_t pt100Fault = pt100.readFault();

  Serial.print("{\"presion_raw\":");
  Serial.print(avgRaw, 1);
  Serial.print(",\"fsr_min\":");
  Serial.print(rawMin);
  Serial.print(",\"fsr_max\":");
  Serial.print(rawMax);
  Serial.print(",\"fsr_voltage\":");
  Serial.print(avgVoltage, 3);
  Serial.print(",\"samples\":");
  Serial.print(sampleCount);
  Serial.print(",\"molde\":");
  Serial.print(moldDetected);
  Serial.print(",\"molde_raw\":");
  Serial.print(moldRaw);
  Serial.print(",\"temp\":");
  Serial.print(temperature, 2);
  Serial.print(",\"pt100_fault\":");
  Serial.print(pt100Fault);
  Serial.print(",\"thinex_raw\":");
  Serial.print(avgThinex, 1);
  Serial.print(",\"thinex_voltage\":");
  Serial.print(thinexVoltage, 3);
  Serial.println("}");

  if (pt100Fault) {
    pt100.clearFault();
  }
}
