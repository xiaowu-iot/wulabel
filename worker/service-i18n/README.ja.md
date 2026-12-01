# 推論サービスパッケージ

Wulabel で作成されたパッケージです。カメラの映像ストリームを取得し、学習済みモデルで検出して、対象が見つかるとアラートを送信します。HTTP の検出 API も提供します。

## 実行

Python 3.9 以降が必要です（PyTorch も GPU も不要です）。

- Windows：`run.bat` をダブルクリック
- Linux：`sh run.sh`

初回実行時は Python 環境を自動で作成し、onnxruntime、opencv、numpy（約 100 MB）をインストールします。2 回目以降はすぐに起動します。

- Linux で Python 環境の作成に失敗する場合（ensurepip が使えない）：先に `sudo apt install python3-venv` を実行してから、もう一度実行してください。
- ダウンロード元を変えたい場合：環境変数 `PIP_INDEX_URL` を設定します。例：`PIP_INDEX_URL=https://mirror.example.com/simple sh run.sh`（Windows は先に `set PIP_INDEX_URL=...` を実行してから `run.bat`）。

NVIDIA の GPU で推論する場合：`requirements.txt` の `onnxruntime` を `onnxruntime-gpu` に置き換え、`venv` フォルダーを削除してから再実行してください。

## 設定：config.json

```jsonc
{
  "model": "model.onnx",
  "gpu": true,                 // onnxruntime-gpu があれば GPU を使用
  "max_side": 1280,            // 検出前にフレームの長辺をこのサイズに縮小。小さいほど高速
  "port": 8090,                // HTTP API のポート
  "interval": 1.0,             // 各ストリームで何秒ごとに 1 フレームを検出するか
  "streams": [
    {
      "name": "北門",
      "url": "rtsp://admin:パスワード@192.168.1.64:554/Streaming/Channels/101",
      "region": [[0.1, 0.4], [0.9, 0.4], [0.9, 1.0], [0.1, 1.0]]  // 任意：検出領域。0～1 の比率座標
    }
  ],
  "alert": {
    "labels": ["ヘルメット未着用"],  // これらのクラスのみアラート。空なら全クラス
    "min_score": 0.5,          // 信頼度のしきい値
    "class_scores": {},        // クラスごとのしきい値（例 {"傷": 0.3}）。書いていないクラスは min_score
    "cooldown": 60,            // 同じストリーム・同じクラスのアラートは N 秒に 1 回まで
    "hours": "07:00-19:00",    // 有効な時間帯。空なら終日。日をまたぐ場合は "22:00-06:00"
    "save_image": true         // アラートのスナップショットを alerts/ に保存
  },
  "webhook": { "url": "http://プラットフォーム/api/alarm", "with_image": false, "headers": {} },
  "mqtt": { "host": "", "port": 1883, "topic": "xlabel/alarm", "username": "", "password": "" },
  "reflux": { "enabled": true, "low": 0.3, "high": 0.5, "interval": 60 },
  "watch": { "dir": "D:/videos", "out": "watch_results", "every": 1.0, "interval": 10, "settle": 5 }  // 任意：フォルダーモード
}
```

- 映像ソースは RTSP、HTTP-FLV、HLS（m3u8）、http 上の MP4 に対応しています。ローカルの動画ファイルのパスも指定でき、テストに使えます（ローカルファイルと http のオンデマンド動画はデフォルトでループ再生）。ローカルの動画は、フォルダーではなくファイルそのものを指定してください（例：`D:\\test\\1.mp4`。JSON ではバックスラッシュを 2 つ重ねるか、`D:/test/1.mp4` と書きます）。ログに「接続に失敗しました」が出続けるときは、まずここを確認してください。フォルダー内の画像を認識したいときは、`POST /predict` で 1 枚ずつ送ってください。ローカル動画を 1 回だけ再生したい場合は、その映像に `"loop": false` を追加します。たくさんの動画をそれぞれ 1 回ずつ見てフォルダーごとに結果を出したい場合は、Wulabel のデプロイページの「一括認識」が便利です。
- 検出領域に入っているかは、検出枠の**下辺の中点**（人や車が立っている位置）で判定します。

## アラートの内容

Webhook（POST JSON）と MQTT に送られるメッセージ：

```json
{
  "stream": "北門",
  "time": "2026-11-01T08:30:15",
  "labels": ["ヘルメット未着用"],
  "detections": [{ "label": "ヘルメット未着用", "score": 0.91, "box": [x, y, w, h] }],
  "width": 1920,
  "height": 1080,
  "image": "alerts/20261101/北門_083015.jpg"
}
```

Webhook で `with_image` を有効にすると、`image_base64` フィールド（枠を描画した JPEG）が追加されます。

## モデルごとの結果

`detections` の各要素のフィールドはモデルによって異なります。`GET /health` と `POST /predict` が返す `task` でモデルの種類がわかります：

| モデル | task | 各要素のフィールド |
|---|---|---|
| 物体検出 | `detect` | `label`、`score`、`box` [x, y, w, h] |
| インスタンスセグメンテーション | `segment` | 同上に加えて `polygon` [x1, y1, x2, y2, …]（対象の輪郭、元画像のピクセル座標） |
| キーポイント | `pose` | 同上に加えて `keypoints` [x, y, v, …]（v が 2 なら検出、0 なら未検出）。アラート画像は `config.json` の `skeleton` で骨格を描画 |
| 画像分類 | `classify` | `label`、`score`（`box` なし）：確率が `min_score` 以上のクラスごとに 1 要素（最大 5 個。マルチラベル分類モデルは上限なし）。分類は画面全体で判定し、`region` では絞り込みません |

## HTTP API

| エンドポイント | 説明 |
|---|---|
| `GET /health` | サービスの状態、各ストリームがオンラインかどうか |
| `GET /alerts?limit=50` | 最近のアラート |
| `GET /alerts/20261101/xxx.jpg` | アラートのスナップショット |
| `POST /predict?conf=0.4` | 画像を 1 枚アップロード（リクエスト本文に画像ファイルをそのまま入れる、JSON `{"image": "base64"}`、またはフォームのフィールド `image` / `file`）すると、検出結果を返します。`conf` を省略すると `alert.min_score` を使います |

```bash
curl -X POST --data-binary @test.jpg "http://127.0.0.1:8090/predict?conf=0.4"
```

## 自社のシステム・ミニプログラム・アプリにつなぐ

認識 API としてだけ使うなら、`streams` は空（`[]`）でかまいません。起動したら `POST /predict` を呼び出します。他の PC から使うときは、`127.0.0.1` をこの PC の LAN IP（Windows は `ipconfig`、Linux は `ip addr` で確認）に置き換え、ファイアウォールでポート（既定 8090）を許可してください。

画像の送り方は 3 通りあります。使いやすいものを選んでください：

- リクエスト本文に画像ファイルをそのまま入れる（`Content-Type: image/jpeg`）
- フォームでアップロード（`multipart/form-data`）、フィールド名は `image` または `file`：ブラウザーの FormData、Python requests の `files=`、ミニプログラムの `uploadFile` はこの方式です
- JSON：`{"image": "画像の base64"}`

`conf` は信頼度のしきい値で、スコアがこれより低い結果は返しません。省略すると `config.json` の `alert.min_score` を使います。

レスポンス例（検出モデル。他のモデルのフィールドは上の「モデルごとの結果」を参照）：

```json
{
  "task": "detect",
  "width": 1920,
  "height": 1080,
  "detections": [
    { "label": "ヘルメット未着用", "score": 0.91, "box": [812.5, 240.0, 96.3, 120.8] }
  ],
  "ms": 35.2
}
```

`box` は [左上 x, 左上 y, 幅, 高さ]（元画像のピクセル）、`ms` は今回の認識にかかったミリ秒です。何も見つからないときは `detections` が空の配列になります。エラー時は 400 と `{"error": "理由"}` を返します。

Python:

```python
import requests

with open("test.jpg", "rb") as f:
    res = requests.post("http://127.0.0.1:8090/predict", files={"image": f}).json()
for d in res["detections"]:
    print(d["label"], d["score"], d.get("box"))
```

Web ページの JavaScript（CORS を許可しているので、ページから直接呼び出せます）：

```js
const fd = new FormData();
fd.append("image", fileInput.files[0]); // <input type="file" id="fileInput">
const res = await fetch("http://127.0.0.1:8090/predict", { method: "POST", body: fd }).then((r) => r.json());
for (const d of res.detections) console.log(d.label, d.score, d.box);
```

注意：

- **ミニプログラム**（WeChat ミニプログラムなど）は管理画面で設定した HTTPS ドメインにしかリクエストできず、この PC の IP には直接つなげません。ミニプログラムから自社の HTTPS バックエンドに画像を送り、バックエンドがここの `/predict` に転送して結果を返すようにしてください。アプリも自社のバックエンド経由をおすすめします。
- この API には**認証がありません**。つながる人は誰でも使えます。社内 LAN だけで使い、インターネットに直接公開しないでください。外部から使う場合は自社のバックエンドの後ろに置き、バックエンドで認証してください。

## フォルダーモード

設定に `watch.dir` を書くと有効になります。サービスが `interval` 秒ごとにこのフォルダー（サブフォルダーを含む）を確認し、新しく入れた画像と動画を自動で認識します。カメラをつなぐ必要はありません。

- ファイルは置かれてから `settle` 秒たち、サイズが変わらなくなってから認識します。コピー中のファイルを途中で認識することはありません。
- 動画は `every` 秒ごとに 1 フレームを取り出します。認識されたクラスごとにボックス付きのスクリーンショットを 1 枚（スコアが最も高いフレーム）保存し、ファイルがあるサブフォルダー（注文番号など）ごとに `out`（既定はサービスパッケージ内の `watch_results/`）に置きます。
- ファイルごとに `watch_results/認識結果.csv` に 1 行追加します：時刻、ファイル、フォルダー、結果、最高スコア、スクリーンショット。
- アラートルール（クラス、信頼度、時間帯）に当てはまったものはいつもどおり Webhook / MQTT で送信し、メッセージに `file` と `folder` の 2 項目が加わります。
- 認識済みのファイルは `watch_results/.wulabel-watch.json` に記録されるので、サービスを再起動しても認識し直しません。ファイルが変更されたら認識し直します。Wulabel の一括認識の結果フォルダーは自動でスキップします。
- `GET /health` の `watch` で、認識したファイル数と最後に認識したファイルを確認できます。

## 現場データの還流

信頼度が `low`～`high` の間で、モデルが判断に迷ったフレームは `reflux/` に保存されます（各ストリームで `interval` 秒ごとに最大 1 枚）。
定期的に `reflux` フォルダーを持ち帰り、Wulabel の「デプロイ」ページで「現場から戻った画像をインポート」をクリックし、アノテーションして再学習すれば、使うほどモデルの精度が上がります。

## ファイル

```
model.onnx / model.json   モデルとクラス
service.py                サービス本体
config.json               設定
alerts/                   アラートのスナップショット
reflux/                   還流画像
watch_results/            フォルダーモードのスクリーンショットと表
logs/service.log          ログ
```
