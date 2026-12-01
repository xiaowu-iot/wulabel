# Inferenz-Servicepaket

Erstellt mit Wulabel. Es liest die Videostreams der Kameras, wertet sie mit dem trainierten Modell aus und sendet einen Alarm, sobald ein Ziel erkannt wird. Außerdem stellt es eine HTTP-API zur Erkennung bereit.

## Ausführen

Benötigt Python 3.9 oder neuer (kein PyTorch und keine Grafikkarte nötig).

- Windows: Doppelklick auf `run.bat`
- Linux: `sh run.sh`

Beim ersten Start wird automatisch eine Python-Umgebung angelegt, und onnxruntime, opencv und numpy werden installiert (ca. 100 MB). Danach startet der Dienst sofort.

- Wenn unter Linux das Anlegen der Python-Umgebung fehlschlägt (ensurepip nicht verfügbar): zuerst `sudo apt install python3-venv` ausführen, dann erneut starten.
- Für einen anderen Paketindex die Umgebungsvariable `PIP_INDEX_URL` setzen, z. B. `PIP_INDEX_URL=https://mirror.example.com/simple sh run.sh` (unter Windows zuerst `set PIP_INDEX_URL=...`, dann `run.bat`).

Inferenz auf einer NVIDIA-GPU: Ersetzen Sie in `requirements.txt` `onnxruntime` durch `onnxruntime-gpu`, löschen Sie den Ordner `venv` und starten Sie erneut.

## Konfiguration: config.json

```jsonc
{
  "model": "model.onnx",
  "gpu": true,                 // GPU verwenden, wenn onnxruntime-gpu installiert ist
  "max_side": 1280,            // lange Bildseite vor der Erkennung auf diese Größe verkleinern; kleiner ist schneller
  "port": 8090,                // Port der HTTP-API
  "interval": 1.0,             // alle N Sekunden ein Bild pro Stream auswerten
  "streams": [
    {
      "name": "Nordtor",
      "url": "rtsp://admin:passwort@192.168.1.64:554/Streaming/Channels/101",
      "region": [[0.1, 0.4], [0.9, 0.4], [0.9, 1.0], [0.1, 1.0]]  // optional: Erkennungsbereich, Koordinaten als Anteil 0–1
    }
  ],
  "alert": {
    "labels": ["ohne_helm"],   // nur bei diesen Klassen alarmieren; leer = alle Klassen
    "min_score": 0.5,          // Konfidenzschwelle
    "class_scores": {},        // Schwelle pro Klasse, z. B. {"Kratzer": 0.3}; andere Klassen nutzen min_score
    "cooldown": 60,            // höchstens ein Alarm pro N Sekunden für denselben Stream und dieselbe Klasse
    "hours": "07:00-19:00",    // aktive Zeit; leer = ganztägig; über Mitternacht "22:00-06:00" schreiben
    "save_image": true         // Alarm-Schnappschüsse in alerts/ speichern
  },
  "webhook": { "url": "http://ihre-plattform/api/alarm", "with_image": false, "headers": {} },
  "mqtt": { "host": "", "port": 1883, "topic": "xlabel/alarm", "username": "", "password": "" },
  "reflux": { "enabled": true, "low": 0.3, "high": 0.5, "interval": 60 },
  "watch": { "dir": "D:/videos", "out": "watch_results", "every": 1.0, "interval": 10, "settle": 5 }  // optional: Ordnermodus
}
```

- Als Quelle gehen RTSP, HTTP-FLV, HLS (m3u8) und MP4 über http. Auch der Pfad zu einer lokalen Videodatei ist möglich, zum Testen (lokale Dateien und http-Videos auf Abruf werden standardmäßig in Schleife abgespielt). Bei einem lokalen Video muss die Datei selbst angegeben werden, z. B. `D:\\test\\1.mp4` (in JSON jeden Backslash doppelt schreiben oder `D:/test/1.mp4` verwenden), nicht nur der Ordner. Meldet das Log ständig „Verbindung fehlgeschlagen“, prüfe zuerst das. Um einen Ordner mit Bildern zu erkennen, schicke sie einzeln per `POST /predict`. Soll ein lokales Video nur einmal laufen, ergänze bei diesem Stream `"loop": false`. Um viele Videos je einmal durchzugehen und Ergebnisse pro Ordner zu erhalten, nutze besser die „Stapelerkennung“ auf der Seite „Bereitstellen“ in Wulabel.
- Der Erkennungsbereich wird anhand des **Mittelpunkts der Unterkante** jeder Box geprüft (dort, wo Person oder Fahrzeug steht).

## Alarmnachricht

Nachricht, die an den Webhook (POST JSON) und per MQTT gesendet wird:

```json
{
  "stream": "Nordtor",
  "time": "2026-11-01T08:30:15",
  "labels": ["ohne_helm"],
  "detections": [{ "label": "ohne_helm", "score": 0.91, "box": [x, y, w, h] }],
  "width": 1920,
  "height": 1080,
  "image": "alerts/20261101/Nordtor_083015.jpg"
}
```

Ist `with_image` beim Webhook aktiviert, kommt ein zusätzliches Feld `image_base64` hinzu (JPEG mit eingezeichneten Boxen).

## Ergebnisse je nach Modelltyp

Die Felder jedes Eintrags in `detections` hängen vom Modell ab. Das Feld `task` in den Antworten von `GET /health` und `POST /predict` zeigt den Typ:

| Modell | task | Felder je Eintrag |
|---|---|---|
| Objekterkennung | `detect` | `label`, `score`, `box` [x, y, w, h] |
| Instanzsegmentierung | `segment` | Wie oben, plus `polygon` [x1, y1, x2, y2, …] (Objektumriss, Pixel des Originalbilds) |
| Keypoints | `pose` | Wie oben, plus `keypoints` [x, y, v, …] (v = 2: gefunden, 0: nicht gefunden); Alarmbilder zeichnen das Skelett nach `skeleton` in `config.json` |
| Bildklassifizierung | `classify` | `label`, `score`, keine `box`: ein Eintrag je Klasse, deren Wahrscheinlichkeit `min_score` erreicht (höchstens 5; bei Multi-Label-Modellen ohne Begrenzung). Die Klassifizierung bewertet das ganze Bild und filtert nicht nach `region` |

## HTTP-API

| Endpunkt | Beschreibung |
|---|---|
| `GET /health` | Dienststatus und ob jeder Stream online ist |
| `GET /alerts?limit=50` | Letzte Alarme |
| `GET /alerts/20261101/xxx.jpg` | Alarm-Schnappschuss |
| `POST /predict?conf=0.4` | Ein Bild hochladen (Bilddatei direkt als Request-Body, JSON `{"image": "base64"}` oder Formularfeld `image` / `file`) und die Erkennungen zurückerhalten. Ohne `conf` gilt `alert.min_score` |

```bash
curl -X POST --data-binary @test.jpg "http://127.0.0.1:8090/predict?conf=0.4"
```

## In eigene Systeme, Miniprogramme oder Apps einbinden

Wenn Sie nur die Erkennungs-API brauchen, kann `streams` leer bleiben (`[]`): Dienst starten und `POST /predict` aufrufen. Von anderen Rechnern aus `127.0.0.1` durch die LAN-IP dieses Rechners ersetzen (`ipconfig` unter Windows, `ip addr` unter Linux) und den Port (Standard 8090) in der Firewall freigeben.

Das Bild lässt sich auf drei Arten senden, nehmen Sie die passende:

- Die Bilddatei direkt als Request-Body (`Content-Type: image/jpeg`)
- Ein Formular (`multipart/form-data`) mit dem Feld `image` oder `file`: FormData im Browser, `files=` bei Python requests und `uploadFile` in Miniprogrammen funktionieren so
- JSON: `{"image": "<Bild als Base64>"}`

`conf` ist die Konfidenzschwelle; Ergebnisse mit niedrigerem Score werden nicht zurückgegeben. Ohne Angabe gilt `alert.min_score` aus `config.json`.

Beispielantwort (Erkennungsmodell; Felder anderer Modelle siehe oben unter „Ergebnisse je nach Modelltyp“):

```json
{
  "task": "detect",
  "width": 1920,
  "height": 1080,
  "detections": [
    { "label": "ohne_helm", "score": 0.91, "box": [812.5, 240.0, 96.3, 120.8] }
  ],
  "ms": 35.2
}
```

`box` ist [x oben links, y oben links, Breite, Höhe] in Pixeln des Originalbilds; `ms` sind die Millisekunden für diese Erkennung. Wird nichts gefunden, ist `detections` ein leeres Array. Bei Fehlern kommt 400 und `{"error": "Grund"}` zurück.

Python:

```python
import requests

with open("test.jpg", "rb") as f:
    res = requests.post("http://127.0.0.1:8090/predict", files={"image": f}).json()
for d in res["detections"]:
    print(d["label"], d["score"], d.get("box"))
```

JavaScript in einer Webseite (CORS ist freigegeben, Seiten können direkt aufrufen):

```js
const fd = new FormData();
fd.append("image", fileInput.files[0]); // <input type="file" id="fileInput">
const res = await fetch("http://127.0.0.1:8090/predict", { method: "POST", body: fd }).then((r) => r.json());
for (const d of res.detections) console.log(d.label, d.score, d.box);
```

Hinweise:

- **Miniprogramme** (z. B. WeChat-Miniprogramme) dürfen nur HTTPS-Domains aufrufen, die in ihrer Verwaltungskonsole eingetragen sind, nicht die IP dieses Rechners. Lassen Sie das Miniprogramm das Bild an Ihr eigenes HTTPS-Backend schicken, das es an `/predict` hier weiterleitet und das Ergebnis zurückgibt. Auch Apps sollten über Ihr Backend gehen.
- Die API hat **keine Authentifizierung**: Wer sie erreicht, kann sie nutzen. Nur im internen Netz verwenden und nicht direkt ins Internet stellen; für Zugriff von außen hinter Ihr eigenes Backend setzen und dort authentifizieren.

## Ordnermodus

Ist in der Konfiguration `watch.dir` gesetzt, ist er aktiv: Der Dienst durchsucht diesen Ordner (samt Unterordnern) alle `interval` Sekunden und erkennt neu hineingelegte Bilder und Videos automatisch, ganz ohne Kamera.

- Eine Datei wird erst erkannt, wenn sie seit `settle` Sekunden dort liegt und sich ihre Größe nicht mehr ändert. Dateien, die gerade noch kopiert werden, werden also nicht halb erkannt.
- Aus Videos wird alle `every` Sekunden ein Frame genommen. Für jede erkannte Klasse wird ein Screenshot mit Boxen gespeichert (der Frame mit dem höchsten Score), sortiert nach dem Unterordner der Datei (z. B. Bestellnummer) unter `out` (standardmäßig `watch_results/` im Servicepaket).
- Jede Datei bekommt eine Zeile in `watch_results/Ergebnisse.csv`: Zeit, Datei, Ordner, Ergebnis, höchster Score, Screenshot.
- Was die Alarmregeln erfüllt (Klassen, Konfidenz, Zeitfenster), wird wie gewohnt per Webhook / MQTT gesendet; die Nachricht enthält zusätzlich `file` und `folder`.
- Erkannte Dateien werden in `watch_results/.wulabel-watch.json` vermerkt, nach einem Neustart des Dienstes wird also nichts doppelt erkannt; geänderte Dateien werden neu erkannt. Ergebnisordner der Wulabel-Stapelerkennung werden automatisch übersprungen.
- Unter `watch` in `GET /health` siehst du, wie viele Dateien erkannt wurden und welche zuletzt.

## Felddaten-Rückfluss

Bilder, bei denen sich das Modell unsicher ist (Konfidenz zwischen `low` und `high`), werden in `reflux/` gespeichert (höchstens eines pro Stream alle `interval` Sekunden).
Kopieren Sie den Ordner `reflux` regelmäßig zurück, klicken Sie in Wulabel auf der Seite „Bereitstellen“ auf „Felddaten-Bilder importieren“, annotieren Sie die Bilder und trainieren Sie neu – so wird das Modell mit der Zeit immer genauer.

## Dateien

```
model.onnx / model.json   Modell und Klassen
service.py                Dienstprogramm
config.json               Konfiguration
alerts/                   Alarm-Schnappschüsse
reflux/                   Bilder aus dem Feld
watch_results/            Screenshots und Tabelle des Ordnermodus
logs/service.log          Log
```
