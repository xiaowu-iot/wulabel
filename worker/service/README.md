# 推理服务包

由 Wulabel 生成。拉取摄像头视频流，用训练好的模型检测，发现目标就推送告警；同时提供 HTTP 检测接口。

## 运行

需要 Python 3.9 及以上（不需要 PyTorch，也不需要显卡）。

- Windows：双击 `run.bat`
- Linux：`sh run.sh`

首次运行会自动创建 Python 环境并安装 onnxruntime、opencv、numpy（约 100MB，使用清华镜像）。之后直接启动。

- Linux 上提示创建 Python 环境失败（ensurepip 不可用）：先执行 `sudo apt install python3-venv`，再重新运行。
- 想换下载源：设置环境变量 `PIP_INDEX_URL`，比如 `PIP_INDEX_URL=https://pypi.org/simple sh run.sh`（Windows 先 `set PIP_INDEX_URL=https://pypi.org/simple` 再运行 `run.bat`）。

有 NVIDIA 显卡想用 GPU 推理：把 `requirements.txt` 里的 `onnxruntime` 换成 `onnxruntime-gpu`，删除 `venv` 文件夹后重新运行。

## 配置 config.json

```jsonc
{
  "model": "model.onnx",
  "gpu": true,                 // 有 onnxruntime-gpu 时用显卡
  "max_side": 1280,            // 检测前把画面长边缩到这个尺寸，越小越快
  "port": 8090,                // HTTP 接口端口
  "interval": 1.0,             // 每路视频每隔几秒检测一帧
  "streams": [
    {
      "name": "北门",
      "url": "rtsp://admin:密码@192.168.1.64:554/Streaming/Channels/101",
      "region": [[0.1, 0.4], [0.9, 0.4], [0.9, 1.0], [0.1, 1.0]]  // 可选：检测区域，0~1 的比例坐标
    }
  ],
  "alert": {
    "labels": ["未戴安全帽"],  // 只对这些类别告警，空表示全部类别
    "min_score": 0.5,          // 置信度阈值
    "class_scores": {},        // 每个类别单独的阈值，如 {"划痕": 0.3}，没写的类别用 min_score
    "cooldown": 60,            // 同一路视频同一类别，多少秒内只告警一次
    "hours": "07:00-19:00",    // 生效时段，空表示全天，跨天写 "22:00-06:00"
    "save_image": true         // 保存告警截图到 alerts/
  },
  "webhook": { "url": "http://你的平台/api/alarm", "with_image": false, "headers": {} },
  "mqtt": { "host": "", "port": 1883, "topic": "xlabel/alarm", "username": "", "password": "" },
  "reflux": { "enabled": true, "low": 0.3, "high": 0.5, "interval": 60 },
  "watch": { "dir": "D:/退货视频", "out": "watch_results", "every": 1.0, "interval": 10, "settle": 5 }  // 可选：文件夹模式
}
```

- 视频源支持 RTSP、HTTP-FLV、HLS（m3u8）、http 上的 MP4，也可以填本地视频文件路径用于测试（本地文件和 http 点播默认循环播放）。本地视频要填到文件本身，比如 `D:\\测试\\1.mp4`（JSON 里反斜杠写两个，或者写成 `D:/测试/1.mp4`），不能只填文件夹；日志一直显示「连接失败」时先查这个。一个文件夹的图片要识别，用 `POST /predict` 逐张传。本地视频只想播一遍的话，给这一路加 `"loop": false`。要把一批视频各看一遍、按文件夹出结果，用 Wulabel 部署页的「批量识别」更方便。
- 检测区域按目标框的**底边中点**判断（人、车站的位置）。

## 告警内容

Webhook（POST JSON）和 MQTT 收到的消息：

```json
{
  "stream": "北门",
  "time": "2026-11-01T08:30:15",
  "labels": ["未戴安全帽"],
  "detections": [{ "label": "未戴安全帽", "score": 0.91, "box": [x, y, w, h] }],
  "width": 1920,
  "height": 1080,
  "image": "alerts/20261101/北门_083015.jpg"
}
```

Webhook 开启 `with_image` 时，会多一个 `image_base64` 字段（带框的 JPEG）。

## 不同模型的结果

`detections` 里每一项的字段随模型而定，`GET /health` 和 `POST /predict` 返回的 `task` 说明是哪种模型：

| 模型 | task | 每一项的字段 |
|---|---|---|
| 目标检测 | `detect` | `label`、`score`、`box` [x, y, w, h] |
| 实例分割 | `segment` | 同上，多一个 `polygon` [x1, y1, x2, y2, …]（目标轮廓，原图像素） |
| 关键点 | `pose` | 同上，多一个 `keypoints` [x, y, v, …]（v 为 2 表示找到了，0 表示没找到）；告警截图按 `config.json` 里的 `skeleton` 画骨架 |
| 图像分类 | `classify` | `label`、`score`，没有 `box`：概率达到 `min_score` 的类别各一项（最多 5 个；多标签分类模型不限个数）。分类按整张画面判断，不按 `region` 过滤 |

## HTTP 接口

| 接口 | 说明 |
|---|---|
| `GET /health` | 服务状态、各路视频是否在线 |
| `GET /alerts?limit=50` | 最近的告警 |
| `GET /alerts/20261101/xxx.jpg` | 告警截图 |
| `POST /predict?conf=0.4` | 上传一张图片（请求体直接放图片文件、JSON `{"image": "base64"}`，或表单字段 `image` / `file`），返回检测结果。不带 `conf` 时用 `alert.min_score` |

```bash
curl -X POST --data-binary @test.jpg "http://127.0.0.1:8090/predict?conf=0.4"
```

## 接进自己的系统、小程序、App

只当识别接口用的话，`streams` 可以留空（`[]`），启动后直接调 `POST /predict`。其他电脑访问时，把 `127.0.0.1` 换成这台电脑的局域网 IP（Windows 用 `ipconfig` 查，Linux 用 `ip addr`），防火墙放行端口（默认 8090）。

图片有三种传法，选顺手的：

- 请求体直接放图片文件（`Content-Type: image/jpeg`）
- 表单上传（`multipart/form-data`），字段名 `image` 或 `file`：网页的 FormData、Python requests 的 `files=`、小程序的 `wx.uploadFile` 都是这种
- JSON：`{"image": "图片的 base64"}`

`conf` 是置信度阈值，分数低于它的结果不返回；不带时用 `config.json` 里 `alert.min_score`。

返回示例（检测模型；其他模型的字段见上面「不同模型的结果」）：

```json
{
  "task": "detect",
  "width": 1920,
  "height": 1080,
  "detections": [
    { "label": "未戴安全帽", "score": 0.91, "box": [812.5, 240.0, 96.3, 120.8] },
    { "label": "安全帽", "score": 0.87, "box": [1204.0, 198.6, 88.1, 104.2] }
  ],
  "ms": 35.2
}
```

`box` 是 [左上角 x, 左上角 y, 宽, 高]，原图像素；`ms` 是这次识别用的毫秒数。什么都没识别到时 `detections` 是空数组。出错时返回 400 和 `{"error": "原因"}`。

Python：

```python
import requests

with open("test.jpg", "rb") as f:
    res = requests.post("http://127.0.0.1:8090/predict", files={"image": f}).json()
for d in res["detections"]:
    print(d["label"], d["score"], d.get("box"))
```

网页 JavaScript（已允许跨域，网页可以直接调）：

```js
const fd = new FormData();
fd.append("image", fileInput.files[0]); // <input type="file" id="fileInput">
const res = await fetch("http://127.0.0.1:8090/predict", { method: "POST", body: fd }).then((r) => r.json());
for (const d of res.detections) console.log(d.label, d.score, d.box);
```

注意：

- **微信小程序**只能请求在小程序后台配置过的 HTTPS 域名，不能直接连这台电脑的 IP。做法是小程序把图片传给你自己的 HTTPS 后端，后端再转发到这里的 `/predict`，把结果返回给小程序。App 也建议这样走自己的后端。
- 接口**没有登录验证**，谁能连上谁就能用。只在内网用，不要直接暴露到公网；要给外网用，放在你自己的后端后面，由后端做鉴权。

## 文件夹模式

配置里写了 `watch.dir` 就会打开：服务每 `interval` 秒扫描一次这个文件夹（包括子文件夹），新放进来的图片和视频自动识别一遍，不用接摄像头。

- 文件要放好 `settle` 秒、大小不再变化才识别，还在复制的不会识别一半。
- 视频每隔 `every` 秒取一帧；识别出的每个类别存一张带框截图（分数最高的那一帧），按文件所在的子文件夹（比如单号）放在 `out`（默认服务包里的 `watch_results/`）。
- 每个文件在 `watch_results/识别结果.csv` 里追加一行：时间、文件、文件夹、结果、最高分、截图。
- 过了告警规则（类别、置信度、时段）的照常推送 Webhook / MQTT，消息里多 `file`、`folder` 两项。
- 识别过的记在 `watch_results/.wulabel-watch.json`，重启服务不会重复识别；文件改过会重新识别。Wulabel 批量识别的结果文件夹会自动跳过。
- `GET /health` 的 `watch` 里能看到识别了几个文件、最近一个是哪个。

## 现场回流

置信度在 `low`～`high` 之间、模型拿不准的画面，会保存到 `reflux/`（每路视频每 `interval` 秒最多一张）。
定期把 `reflux` 文件夹拷回来，在 Wulabel 的「部署」页点「导入现场回流图片」，标注后重新训练，模型会越用越准。

## 文件

```
model.onnx / model.json   模型和类别
service.py                服务程序
config.json               配置
alerts/                   告警截图
reflux/                   回流图片
watch_results/            文件夹模式的截图和表格
logs/service.log          运行日志
```
