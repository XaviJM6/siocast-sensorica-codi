# Sensorització i control del procés d'injecció sobre motlles de silicona — Codi

Codi font del sistema de sensorització desenvolupat al Treball de Final de Grau (TFE)
sobre el perifèric d'injecció de SIOCAST. Aquest repositori recull la cadena
d'adquisició i processament de dades; la memòria del treball s'hi refereix com a annex.

## Estructura

- `arduino/fsr_test/fsr_test.ino` — Firmware de la placa Arduino. Llegeix els quatre
  canals (PT100 via MAX31865, Thinex amb condicionament MCP6002, FSR i detecció de
  motlle amb LM393), promitja per finestra i emet una trama JSON pel port sèrie.
- `backend/main.py` — Pont sèrie–WebSocket: llegeix el port sèrie, calibra els sensors
  i distribueix les dades cap al dashboard en temps real.
- `backend/thermal_twin.py` — Model tèrmic 3D (solver de conducció transitòria) que
  estima la temperatura del centre del motlle i prediu el fi del cicle de vulcanització,
  amb referències analítiques de validació.
- `backend/vulcanization.py` — Lògica del cicle de vulcanització.
- `backend/test_*.py` — Proves del model tèrmic i de la vulcanització.

## Requisits

- Python 3.10 o superior.
- Dependències: vegeu `requirements.txt` (`pip install -r requirements.txt`).
- Per al firmware: Arduino IDE amb les biblioteques Adafruit MAX31865 i Adafruit BusIO.

## Execució del backend

```bash
pip install -r requirements.txt
python backend/main.py
```

El backend obre el port sèrie de l'Arduino i serveix les dades per WebSocket al
dashboard local.
