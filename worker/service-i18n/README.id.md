# Paket layanan inferensi

Dibuat oleh Wulabel. Paket ini mengambil stream video kamera, menjalankan model hasil pelatihan untuk mendeteksi, dan mengirim alarm saat target ditemukan. Paket ini juga menyediakan API deteksi HTTP.

## Menjalankan

Membutuhkan Python 3.9 atau lebih baru (tidak perlu PyTorch maupun kartu grafis).

- Windows: klik dua kali `run.bat`
- Linux: `sh run.sh`

Saat pertama kali dijalankan, lingkungan Python dibuat otomatis lalu onnxruntime, opencv, dan numpy diinstal (sekitar 100 MB). Setelah itu langsung berjalan.

- Jika di Linux pembuatan lingkungan Python gagal (ensurepip tidak tersedia): jalankan dulu `sudo apt install python3-venv`, lalu jalankan lagi.
- Untuk memakai indeks paket lain, atur variabel lingkungan `PIP_INDEX_URL`, misalnya `PIP_INDEX_URL=https://mirror.example.com/simple sh run.sh` (di Windows jalankan dulu `set PIP_INDEX_URL=...`, lalu `run.bat`).

Untuk inferensi dengan GPU NVIDIA: ganti `onnxruntime` menjadi `onnxruntime-gpu` di `requirements.txt`, hapus folder `venv`, lalu jalankan lagi.

## Konfigurasi config.json

```jsonc
{
  "model": "model.onnx",
  "gpu": true,                 // pakai GPU jika onnxruntime-gpu terpasang
  "max_side": 1280,            // perkecil sisi panjang frame ke ukuran ini sebelum deteksi; makin kecil makin cepat
  "port": 8090,                // port API HTTP
  "interval": 1.0,             // deteksi satu frame setiap N detik per stream
  "streams": [
    {
      "name": "Gerbang utara",
      "url": "rtsp://admin:katasandi@192.168.1.64:554/Streaming/Channels/101",
      "region": [[0.1, 0.4], [0.9, 0.4], [0.9, 1.0], [0.1, 1.0]]  // opsional: area deteksi, koordinat rasio 0–1
    }
  ],
  "alert": {
    "labels": ["tanpa_helm"],  // hanya beri alarm untuk kelas ini; kosong berarti semua kelas
    "min_score": 0.5,          // ambang keyakinan
    "class_scores": {},        // ambang per kelas, mis. {"goresan": 0.3}; kelas lain memakai min_score
    "cooldown": 60,            // paling banyak satu alarm per N detik untuk stream dan kelas yang sama
    "hours": "07:00-19:00",    // jam aktif; kosong berarti sepanjang hari; melewati tengah malam tulis "22:00-06:00"
    "save_image": true         // simpan tangkapan alarm ke alerts/
  },
  "webhook": { "url": "http://platform-anda/api/alarm", "with_image": false, "headers": {} },
  "mqtt": { "host": "", "port": 1883, "topic": "xlabel/alarm", "username": "", "password": "" },
  "reflux": { "enabled": true, "low": 0.3, "high": 0.5, "interval": 60 },
  "watch": { "dir": "D:/videos", "out": "watch_results", "every": 1.0, "interval": 10, "settle": 5 }  // opsional: mode folder
}
```

- Sumber video mendukung RTSP, HTTP-FLV, HLS (m3u8), dan MP4 lewat http, juga bisa berupa path file video lokal untuk pengujian (file lokal dan video on-demand lewat http diputar berulang secara default). File video lokal harus diisi sampai ke file-nya sendiri, misalnya `D:\\test\\1.mp4` (di JSON tulis backslash dua kali, atau tulis `D:/test/1.mp4`), jangan hanya foldernya; kalau log terus menampilkan "Gagal terhubung", periksa ini dulu. Untuk mengenali satu folder gambar, kirim gambarnya satu per satu dengan `POST /predict`. Agar video lokal hanya diputar sekali, tambahkan `"loop": false` pada stream itu. Untuk memeriksa banyak video masing-masing sekali dengan hasil per folder, lebih mudah memakai "Pengenalan massal" di halaman Deploy Wulabel.
- Area deteksi diperiksa berdasarkan **titik tengah sisi bawah** setiap kotak (tempat orang atau kendaraan berdiri).

## Isi alarm

Pesan yang dikirim ke Webhook (POST JSON) dan MQTT:

```json
{
  "stream": "Gerbang utara",
  "time": "2026-11-01T08:30:15",
  "labels": ["tanpa_helm"],
  "detections": [{ "label": "tanpa_helm", "score": 0.91, "box": [x, y, w, h] }],
  "width": 1920,
  "height": 1080,
  "image": "alerts/20261101/Gerbang utara_083015.jpg"
}
```

Jika `with_image` diaktifkan pada Webhook, ada tambahan field `image_base64` (JPEG dengan kotak tergambar).

## Hasil menurut jenis model

Field setiap item di `detections` bergantung pada model. Field `task` yang dikembalikan `GET /health` dan `POST /predict` menunjukkan jenisnya:

| Model | task | Field setiap item |
|---|---|---|
| Deteksi objek | `detect` | `label`, `score`, `box` [x, y, w, h] |
| Segmentasi instans | `segment` | Sama, ditambah `polygon` [x1, y1, x2, y2, …] (kontur objek, piksel gambar asli) |
| Keypoint | `pose` | Sama, ditambah `keypoints` [x, y, v, …] (v = 2: ditemukan, 0: tidak ditemukan); gambar alarm menggambar kerangka sesuai `skeleton` di `config.json` |
| Klasifikasi gambar | `classify` | `label`, `score`, tanpa `box`: satu item untuk setiap kelas yang probabilitasnya mencapai `min_score` (maksimal 5; tanpa batas untuk model multi-label). Klasifikasi menilai seluruh frame dan tidak disaring dengan `region` |

## API HTTP

| Endpoint | Keterangan |
|---|---|
| `GET /health` | Status layanan dan apakah setiap stream online |
| `GET /alerts?limit=50` | Alarm terbaru |
| `GET /alerts/20261101/xxx.jpg` | Tangkapan alarm |
| `POST /predict?conf=0.4` | Unggah satu gambar (file gambar langsung sebagai body permintaan, JSON `{"image": "base64"}`, atau field formulir `image` / `file`) dan dapatkan hasil deteksi. Tanpa `conf`, dipakai `alert.min_score` |

```bash
curl -X POST --data-binary @test.jpg "http://127.0.0.1:8090/predict?conf=0.4"
```

## Menghubungkan ke sistem, mini program, atau aplikasi Anda

Jika hanya perlu API pengenalan, `streams` boleh dikosongkan (`[]`): jalankan layanan lalu panggil `POST /predict`. Dari komputer lain, ganti `127.0.0.1` dengan IP LAN komputer ini (cek dengan `ipconfig` di Windows, `ip addr` di Linux) dan izinkan port-nya (default 8090) di firewall.

Ada tiga cara mengirim gambar, pilih yang paling mudah:

- File gambar langsung sebagai body permintaan (`Content-Type: image/jpeg`)
- Unggah formulir (`multipart/form-data`) dengan field `image` atau `file`: FormData di browser, `files=` di Python requests, dan `uploadFile` di mini program bekerja seperti ini
- JSON: `{"image": "<gambar dalam base64>"}`

`conf` adalah ambang keyakinan; hasil dengan skor lebih rendah tidak dikembalikan. Jika tidak diisi, dipakai `alert.min_score` dari `config.json`.

Contoh respons (model deteksi; field model lain lihat "Hasil menurut jenis model" di atas):

```json
{
  "task": "detect",
  "width": 1920,
  "height": 1080,
  "detections": [
    { "label": "tanpa_helm", "score": 0.91, "box": [812.5, 240.0, 96.3, 120.8] }
  ],
  "ms": 35.2
}
```

`box` adalah [x kiri atas, y kiri atas, lebar, tinggi] dalam piksel gambar asli; `ms` adalah lama pengenalan ini dalam milidetik. Jika tidak ada yang dikenali, `detections` berupa array kosong. Saat error dikembalikan 400 dan `{"error": "alasan"}`.

Python:

```python
import requests

with open("test.jpg", "rb") as f:
    res = requests.post("http://127.0.0.1:8090/predict", files={"image": f}).json()
for d in res["detections"]:
    print(d["label"], d["score"], d.get("box"))
```

JavaScript di halaman web (CORS diizinkan, halaman bisa memanggil langsung):

```js
const fd = new FormData();
fd.append("image", fileInput.files[0]); // <input type="file" id="fileInput">
const res = await fetch("http://127.0.0.1:8090/predict", { method: "POST", body: fd }).then((r) => r.json());
for (const d of res.detections) console.log(d.label, d.score, d.box);
```

Catatan:

- **Mini program** (misalnya mini program WeChat) hanya boleh memanggil domain HTTPS yang terdaftar di konsol admin-nya, tidak bisa langsung ke IP komputer ini. Buat mini program mengirim gambar ke backend HTTPS Anda sendiri, lalu backend meneruskannya ke `/predict` di sini dan mengembalikan hasilnya. Aplikasi juga sebaiknya lewat backend Anda.
- API ini **tidak punya autentikasi**: siapa pun yang bisa terhubung dapat memakainya. Gunakan hanya di jaringan internal dan jangan dibuka langsung ke internet; untuk akses dari luar, taruh di belakang backend Anda sendiri dan lakukan autentikasi di sana.

## Mode folder

Aktif jika `watch.dir` diisi di konfigurasi: layanan memindai folder ini (termasuk subfolder) setiap `interval` detik dan otomatis mengenali gambar dan video baru yang dimasukkan, tanpa perlu kamera.

- File baru dikenali setelah berada di tempatnya selama `settle` detik dan ukurannya tidak berubah lagi, jadi file yang masih disalin tidak dikenali setengah jalan.
- Dari video diambil satu frame setiap `every` detik; untuk setiap kelas yang dikenali disimpan satu tangkapan layar berkotak (frame dengan skor tertinggi), dikelompokkan menurut subfolder tempat file berada (misalnya nomor pesanan) di `out` (bawaannya `watch_results/` di paket layanan).
- Setiap file menambah satu baris di `watch_results/hasil.csv`: waktu, file, folder, hasil, skor tertinggi, tangkapan layar.
- Yang memenuhi aturan alarm (kelas, keyakinan, jam aktif) tetap dikirim lewat Webhook / MQTT seperti biasa, dan pesannya mendapat dua isian tambahan: `file` dan `folder`.
- File yang sudah dikenali dicatat di `watch_results/.wulabel-watch.json`, jadi setelah layanan dijalankan ulang tidak dikenali dua kali; file yang berubah akan dikenali lagi. Folder hasil pengenalan massal Wulabel otomatis dilewati.
- Bagian `watch` di `GET /health` menunjukkan berapa file yang sudah dikenali dan file mana yang terakhir.

## Data balik dari lapangan

Frame yang membuat model ragu (keyakinan antara `low` dan `high`) disimpan ke `reflux/` (paling banyak satu per stream setiap `interval` detik).
Salin folder `reflux` secara berkala, klik "Impor gambar dari lapangan" di halaman "Deploy" pada Wulabel, anotasi gambarnya, lalu latih ulang — model makin akurat seiring pemakaian.

## File

```
model.onnx / model.json   model dan kelas
service.py                program layanan
config.json               konfigurasi
alerts/                   tangkapan alarm
reflux/                   gambar dari lapangan
watch_results/            tangkapan layar dan tabel mode folder
logs/service.log          log
```
