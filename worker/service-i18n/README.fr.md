# Package de service d'inférence

Généré par Wulabel. Il récupère les flux vidéo des caméras, les analyse avec le modèle entraîné et envoie une alerte dès qu'une cible est détectée. Il fournit aussi une API HTTP de détection.

## Exécution

Nécessite Python 3.9 ou plus récent (ni PyTorch ni carte graphique ne sont nécessaires).

- Windows : double-cliquez sur `run.bat`
- Linux : `sh run.sh`

Au premier lancement, un environnement Python est créé automatiquement et onnxruntime, opencv et numpy sont installés (environ 100 Mo). Ensuite, le service démarre directement.

- Si sous Linux la création de l'environnement Python échoue (ensurepip indisponible) : exécutez d'abord `sudo apt install python3-venv`, puis relancez.
- Pour utiliser un autre index de paquets, définissez la variable d'environnement `PIP_INDEX_URL`, par exemple `PIP_INDEX_URL=https://mirror.example.com/simple sh run.sh` (sous Windows, d'abord `set PIP_INDEX_URL=...`, puis `run.bat`).

Pour l'inférence sur un GPU NVIDIA : remplacez `onnxruntime` par `onnxruntime-gpu` dans `requirements.txt`, supprimez le dossier `venv` puis relancez.

## Configuration : config.json

```jsonc
{
  "model": "model.onnx",
  "gpu": true,                 // utilise le GPU si onnxruntime-gpu est installé
  "max_side": 1280,            // réduit le grand côté de chaque image à cette taille avant détection ; plus petit = plus rapide
  "port": 8090,                // port de l'API HTTP
  "interval": 1.0,             // analyse une image toutes les N secondes pour chaque flux
  "streams": [
    {
      "name": "Porte nord",
      "url": "rtsp://admin:motdepasse@192.168.1.64:554/Streaming/Channels/101",
      "region": [[0.1, 0.4], [0.9, 0.4], [0.9, 1.0], [0.1, 1.0]]  // facultatif : zone de détection, coordonnées en proportions 0–1
    }
  ],
  "alert": {
    "labels": ["sans_casque"],  // n'alerter que pour ces classes ; vide = toutes les classes
    "min_score": 0.5,          // seuil de confiance
    "class_scores": {},        // seuil par classe, ex. {"rayure": 0.3} ; les autres classes utilisent min_score
    "cooldown": 60,            // au plus une alerte toutes les N secondes pour un même flux et une même classe
    "hours": "07:00-19:00",    // plage horaire active ; vide = toute la journée ; à cheval sur minuit, écrire "22:00-06:00"
    "save_image": true         // enregistre les captures d'alerte dans alerts/
  },
  "webhook": { "url": "http://votre-plateforme/api/alarm", "with_image": false, "headers": {} },
  "mqtt": { "host": "", "port": 1883, "topic": "xlabel/alarm", "username": "", "password": "" },
  "reflux": { "enabled": true, "low": 0.3, "high": 0.5, "interval": 60 },
  "watch": { "dir": "D:/videos", "out": "watch_results", "every": 1.0, "interval": 10, "settle": 5 }  // facultatif : mode dossier
}
```

- Les sources peuvent être des flux RTSP, HTTP-FLV, HLS (m3u8) ou MP4 via http. Une source peut aussi être le chemin d'un fichier vidéo local, pour les tests (les fichiers locaux et les vidéos à la demande via http sont lus en boucle par défaut). Pour une vidéo locale, indiquez le fichier lui-même, par exemple `D:\\test\\1.mp4` (en JSON, doublez chaque barre oblique inverse ou écrivez `D:/test/1.mp4`), pas seulement le dossier ; si le journal affiche sans arrêt « Échec de la connexion », vérifiez d'abord ce point. Pour reconnaître un dossier d'images, envoyez-les une par une avec `POST /predict`. Pour lire une vidéo locale une seule fois, ajoutez `"loop": false` à ce flux. Pour passer en revue un lot de vidéos une fois chacune, avec des résultats par dossier, utilisez plutôt la « Reconnaissance par lot » de la page Déploiement de Wulabel.
- La zone de détection est évaluée sur le **milieu du bord inférieur** de chaque boîte (là où se tient la personne ou le véhicule).

## Contenu de l'alerte

Message envoyé au Webhook (POST JSON) et via MQTT :

```json
{
  "stream": "Porte nord",
  "time": "2026-11-01T08:30:15",
  "labels": ["sans_casque"],
  "detections": [{ "label": "sans_casque", "score": 0.91, "box": [x, y, w, h] }],
  "width": 1920,
  "height": 1080,
  "image": "alerts/20261101/Porte nord_083015.jpg"
}
```

Si `with_image` est activé pour le Webhook, un champ `image_base64` supplémentaire est ajouté (JPEG avec les boîtes dessinées).

## Résultats selon le type de modèle

Les champs de chaque élément de `detections` dépendent du modèle. Le champ `task` renvoyé par `GET /health` et `POST /predict` indique son type :

| Modèle | task | Champs de chaque élément |
|---|---|---|
| Détection d'objets | `detect` | `label`, `score`, `box` [x, y, w, h] |
| Segmentation d'instances | `segment` | Idem, plus `polygon` [x1, y1, x2, y2, …] (contour de l'objet, pixels de l'image d'origine) |
| Points clés | `pose` | Idem, plus `keypoints` [x, y, v, …] (v = 2 : trouvé, 0 : non trouvé) ; les captures d'alerte tracent le squelette selon `skeleton` dans `config.json` |
| Classification d'images | `classify` | `label`, `score`, sans `box` : un élément par classe dont la probabilité atteint `min_score` (5 au plus ; sans limite pour les modèles multi-étiquettes). La classification porte sur l'image entière et ne filtre pas par `region` |

## API HTTP

| Point d'accès | Description |
|---|---|
| `GET /health` | État du service et disponibilité de chaque flux |
| `GET /alerts?limit=50` | Alertes récentes |
| `GET /alerts/20261101/xxx.jpg` | Capture d'une alerte |
| `POST /predict?conf=0.4` | Envoie une image (fichier image brut dans le corps de la requête, JSON `{"image": "base64"}`, ou champ de formulaire `image` / `file`) et renvoie les détections. Sans `conf`, `alert.min_score` est utilisé |

```bash
curl -X POST --data-binary @test.jpg "http://127.0.0.1:8090/predict?conf=0.4"
```

## Brancher sur votre système, mini-programme ou app

Si vous n'avez besoin que de l'API de reconnaissance, `streams` peut rester vide (`[]`) : lancez le service et appelez `POST /predict`. Depuis d'autres ordinateurs, remplacez `127.0.0.1` par l'IP locale de cet ordinateur (`ipconfig` sous Windows, `ip addr` sous Linux) et autorisez le port (8090 par défaut) dans le pare-feu.

L'image peut être envoyée de trois façons, choisissez la plus pratique :

- Le fichier image brut dans le corps de la requête (`Content-Type: image/jpeg`)
- Un formulaire (`multipart/form-data`) avec le champ `image` ou `file` : FormData du navigateur, `files=` de Python requests et `uploadFile` des mini-programmes fonctionnent ainsi
- JSON : `{"image": "<l'image en base64>"}`

`conf` est le seuil de confiance ; les résultats dont le score est inférieur ne sont pas renvoyés. Sans lui, `alert.min_score` de `config.json` est utilisé.

Exemple de réponse (modèle de détection ; pour les autres modèles, voir « Résultats selon le type de modèle » plus haut) :

```json
{
  "task": "detect",
  "width": 1920,
  "height": 1080,
  "detections": [
    { "label": "sans_casque", "score": 0.91, "box": [812.5, 240.0, 96.3, 120.8] }
  ],
  "ms": 35.2
}
```

`box` vaut [x du coin supérieur gauche, y du coin supérieur gauche, largeur, hauteur] en pixels de l'image d'origine ; `ms` est la durée de cette reconnaissance en millisecondes. Si rien n'est trouvé, `detections` est un tableau vide. En cas d'erreur, la réponse est 400 avec `{"error": "raison"}`.

Python:

```python
import requests

with open("test.jpg", "rb") as f:
    res = requests.post("http://127.0.0.1:8090/predict", files={"image": f}).json()
for d in res["detections"]:
    print(d["label"], d["score"], d.get("box"))
```

JavaScript dans une page web (CORS autorisé, la page peut appeler directement) :

```js
const fd = new FormData();
fd.append("image", fileInput.files[0]); // <input type="file" id="fileInput">
const res = await fetch("http://127.0.0.1:8090/predict", { method: "POST", body: fd }).then((r) => r.json());
for (const d of res.detections) console.log(d.label, d.score, d.box);
```

À noter :

- Les **mini-programmes** (comme ceux de WeChat) ne peuvent appeler que des domaines HTTPS déclarés dans leur console, pas l'IP de cet ordinateur. Faites envoyer l'image par le mini-programme à votre propre backend HTTPS, qui la transmet à `/predict` ici et renvoie le résultat. Pour les apps, passez aussi de préférence par votre backend.
- L'API n'a **aucune authentification** : quiconque peut la joindre peut l'utiliser. Utilisez-la uniquement sur le réseau interne et ne l'exposez pas directement sur Internet ; pour un accès externe, placez-la derrière votre propre backend et faites l'authentification là.

## Mode dossier

Il s'active dès que `watch.dir` est renseigné dans la configuration : le service parcourt ce dossier (sous-dossiers compris) toutes les `interval` secondes et reconnaît automatiquement les nouvelles images et vidéos qu'on y dépose, sans caméra.

- Un fichier n'est reconnu qu'après être resté en place `settle` secondes sans que sa taille change : un fichier en cours de copie n'est pas reconnu à moitié.
- Pour les vidéos, une image est analysée toutes les `every` secondes ; pour chaque classe reconnue, une capture avec les boîtes est enregistrée (l'image au score le plus élevé), rangée selon le sous-dossier du fichier (par exemple le numéro de commande) dans `out` (par défaut `watch_results/` dans le package).
- Chaque fichier ajoute une ligne à `watch_results/resultats.csv` : heure, fichier, dossier, résultat, score max, capture.
- Ce qui passe les règles d'alerte (classes, confiance, plages horaires) est envoyé par Webhook / MQTT comme d'habitude, avec deux champs en plus dans le message : `file` et `folder`.
- Les fichiers reconnus sont notés dans `watch_results/.wulabel-watch.json` : après un redémarrage du service, ils ne sont pas reconnus une seconde fois ; un fichier modifié est reconnu à nouveau. Les dossiers de résultats de la reconnaissance par lot de Wulabel sont ignorés automatiquement.
- `watch` dans `GET /health` indique combien de fichiers ont été reconnus et lequel est le dernier.

## Retour du terrain

Les images sur lesquelles le modèle hésite (confiance entre `low` et `high`) sont enregistrées dans `reflux/` (au plus une par flux toutes les `interval` secondes).
Rapatriez régulièrement le dossier `reflux`, cliquez sur « Importer des images remontées du terrain » dans la page « Déploiement » de Wulabel, annotez-les et réentraînez : plus vous l'utilisez, plus le modèle devient précis.

## Fichiers

```
model.onnx / model.json   modèle et classes
service.py                programme du service
config.json               configuration
alerts/                   captures d'alerte
reflux/                   images du terrain
watch_results/            captures et tableau du mode dossier
logs/service.log          journal
```
