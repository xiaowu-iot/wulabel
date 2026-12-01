# Pacote de serviço de inferência

Gerado pelo Wulabel. Captura os streams de vídeo das câmeras, roda o modelo treinado sobre eles e envia um alarme quando encontra um alvo. Também oferece uma API HTTP de detecção.

## Execução

Requer Python 3.9 ou superior (não precisa de PyTorch nem de placa de vídeo).

- Windows: clique duas vezes em `run.bat`
- Linux: `sh run.sh`

Na primeira execução, um ambiente Python é criado e onnxruntime, opencv e numpy são instalados (cerca de 100 MB). Depois disso, inicia direto.

- Se no Linux a criação do ambiente Python falhar (ensurepip indisponível): execute primeiro `sudo apt install python3-venv` e rode de novo.
- Para usar outro índice de pacotes, defina a variável de ambiente `PIP_INDEX_URL`, por exemplo `PIP_INDEX_URL=https://mirror.example.com/simple sh run.sh` (no Windows, primeiro `set PIP_INDEX_URL=...` e depois `run.bat`).

Para fazer inferência numa GPU NVIDIA: troque `onnxruntime` por `onnxruntime-gpu` em `requirements.txt`, apague a pasta `venv` e execute novamente.

## Configuração: config.json

```jsonc
{
  "model": "model.onnx",
  "gpu": true,                 // usa a GPU quando onnxruntime-gpu estiver instalado
  "max_side": 1280,            // reduz o lado maior de cada quadro a este tamanho antes da detecção; menor é mais rápido
  "port": 8090,                // porta da API HTTP
  "interval": 1.0,             // detecta um quadro a cada N segundos em cada stream
  "streams": [
    {
      "name": "Portão norte",
      "url": "rtsp://admin:senha@192.168.1.64:554/Streaming/Channels/101",
      "region": [[0.1, 0.4], [0.9, 0.4], [0.9, 1.0], [0.1, 1.0]]  // opcional: região de detecção, coordenadas em proporção 0–1
    }
  ],
  "alert": {
    "labels": ["sem_capacete"],  // só gera alarme para estas classes; vazio = todas as classes
    "min_score": 0.5,          // limiar de confiança
    "class_scores": {},        // limiar por classe, ex.: {"risco": 0.3}; as outras classes usam min_score
    "cooldown": 60,            // no máximo um alarme a cada N segundos para o mesmo stream e classe
    "hours": "07:00-19:00",    // horário ativo; vazio = o dia todo; passando da meia-noite, escreva "22:00-06:00"
    "save_image": true         // salva capturas dos alarmes em alerts/
  },
  "webhook": { "url": "http://sua-plataforma/api/alarm", "with_image": false, "headers": {} },
  "mqtt": { "host": "", "port": 1883, "topic": "xlabel/alarm", "username": "", "password": "" },
  "reflux": { "enabled": true, "low": 0.3, "high": 0.5, "interval": 60 },
  "watch": { "dir": "D:/videos", "out": "watch_results", "every": 1.0, "interval": 10, "settle": 5 }  // opcional: modo pasta
}
```

- Os streams podem ser RTSP, HTTP-FLV, HLS (m3u8) ou MP4 via http. Também podem ser o caminho de um arquivo de vídeo local, para testes (arquivos locais e vídeos sob demanda via http repetem em loop por padrão). Um vídeo local precisa apontar para o próprio arquivo, por exemplo `D:\\test\\1.mp4` (no JSON, escreva cada barra invertida duas vezes ou use `D:/test/1.mp4`), e não só para a pasta; se o log mostrar sem parar "Falha na conexão", confira isso primeiro. Para reconhecer uma pasta de imagens, envie uma por vez com `POST /predict`. Para reproduzir um vídeo local só uma vez, adicione `"loop": false` a esse stream. Para passar por um lote de vídeos uma vez cada, com resultados por pasta, é mais prático usar o "Reconhecimento em lote" da página Implantar do Wulabel.
- A região de detecção é verificada pelo **ponto central da borda inferior** de cada caixa (onde a pessoa ou o veículo está).

## Mensagem de alarme

Mensagens enviadas ao Webhook (POST JSON) e ao MQTT:

```json
{
  "stream": "Portão norte",
  "time": "2026-11-01T08:30:15",
  "labels": ["sem_capacete"],
  "detections": [{ "label": "sem_capacete", "score": 0.91, "box": [x, y, w, h] }],
  "width": 1920,
  "height": 1080,
  "image": "alerts/20261101/Portão norte_083015.jpg"
}
```

Com `with_image` ativado no Webhook, é incluído um campo extra `image_base64` (JPEG com as caixas desenhadas).

## Resultados por tipo de modelo

Os campos de cada item em `detections` dependem do modelo. O `task` retornado por `GET /health` e `POST /predict` indica qual é o tipo:

| Modelo | task | Campos de cada item |
|---|---|---|
| Detecção de objetos | `detect` | `label`, `score`, `box` [x, y, w, h] |
| Segmentação de instâncias | `segment` | O mesmo, mais `polygon` [x1, y1, x2, y2, …] (contorno do objeto, pixels da imagem original) |
| Pontos-chave | `pose` | O mesmo, mais `keypoints` [x, y, v, …] (v = 2: encontrado, 0: não encontrado); as capturas de alarme desenham o esqueleto conforme `skeleton` no `config.json` |
| Classificação de imagens | `classify` | `label`, `score`, sem `box`: um item para cada classe cuja probabilidade atinge `min_score` (até 5; sem limite em modelos multirrótulo). A classificação avalia o quadro inteiro e não filtra por `region` |

## API HTTP

| Endpoint | Descrição |
|---|---|
| `GET /health` | Status do serviço e se cada stream está online |
| `GET /alerts?limit=50` | Alarmes recentes |
| `GET /alerts/20261101/xxx.jpg` | Captura do alarme |
| `POST /predict?conf=0.4` | Envia uma imagem (o arquivo de imagem direto no corpo da requisição, JSON `{"image": "base64"}`, ou o campo de formulário `image` / `file`) e retorna as detecções. Sem `conf`, usa `alert.min_score` |

```bash
curl -X POST --data-binary @test.jpg "http://127.0.0.1:8090/predict?conf=0.4"
```

## Integrar ao seu sistema, miniprograma ou app

Se você só precisa da API de reconhecimento, `streams` pode ficar vazio (`[]`): inicie o serviço e chame `POST /predict`. De outros computadores, troque `127.0.0.1` pelo IP de rede local deste computador (`ipconfig` no Windows, `ip addr` no Linux) e libere a porta (8090 por padrão) no firewall.

Há três formas de enviar a imagem; use a mais prática:

- O arquivo de imagem direto no corpo da requisição (`Content-Type: image/jpeg`)
- Um formulário (`multipart/form-data`) com o campo `image` ou `file`: FormData do navegador, `files=` do Python requests e `uploadFile` dos miniprogramas funcionam assim
- JSON: `{"image": "<a imagem em base64>"}`

`conf` é o limiar de confiança; resultados com pontuação menor não são retornados. Sem ele, usa `alert.min_score` do `config.json`.

Exemplo de resposta (modelo de detecção; para outros modelos veja "Resultados por tipo de modelo" acima):

```json
{
  "task": "detect",
  "width": 1920,
  "height": 1080,
  "detections": [
    { "label": "sem_capacete", "score": 0.91, "box": [812.5, 240.0, 96.3, 120.8] }
  ],
  "ms": 35.2
}
```

`box` é [x do canto superior esquerdo, y do canto superior esquerdo, largura, altura] em pixels da imagem original; `ms` é quantos milissegundos este reconhecimento levou. Se nada for encontrado, `detections` é um array vazio. Em caso de erro, retorna 400 e `{"error": "motivo"}`.

Python:

```python
import requests

with open("test.jpg", "rb") as f:
    res = requests.post("http://127.0.0.1:8090/predict", files={"image": f}).json()
for d in res["detections"]:
    print(d["label"], d["score"], d.get("box"))
```

JavaScript numa página web (CORS liberado, a página pode chamar diretamente):

```js
const fd = new FormData();
fd.append("image", fileInput.files[0]); // <input type="file" id="fileInput">
const res = await fetch("http://127.0.0.1:8090/predict", { method: "POST", body: fd }).then((r) => r.json());
for (const d of res.detections) console.log(d.label, d.score, d.box);
```

Observações:

- **Miniprogramas** (como os do WeChat) só podem chamar domínios HTTPS configurados no painel, não o IP deste computador. Faça o miniprograma enviar a imagem para o seu próprio backend HTTPS, que a repassa para `/predict` aqui e devolve o resultado. Para apps também é recomendado passar pelo seu backend.
- A API **não tem autenticação**: qualquer um que consiga se conectar pode usá-la. Use só na rede interna e não a exponha diretamente à internet; para acesso externo, coloque-a atrás do seu próprio backend e faça a autenticação lá.

## Modo pasta

É ativado ao preencher `watch.dir` na configuração: o serviço verifica esta pasta (incluindo subpastas) a cada `interval` segundos e reconhece automaticamente as imagens e vídeos novos colocados nela, sem precisar de câmera.

- Um arquivo só é reconhecido depois de estar no lugar há `settle` segundos e de o tamanho parar de mudar, então um arquivo ainda sendo copiado não é reconhecido pela metade.
- Dos vídeos, é analisado um quadro a cada `every` segundos; para cada classe reconhecida é salva uma captura com caixas (o quadro com a maior pontuação), organizada pela subpasta onde o arquivo está (por exemplo, número do pedido) dentro de `out` (por padrão, `watch_results/` no pacote de serviço).
- Cada arquivo acrescenta uma linha em `watch_results/resultados.csv`: hora, arquivo, pasta, resultado, pontuação máxima, captura.
- O que passar nas regras de alarme (classes, confiança, horário) é enviado por Webhook / MQTT normalmente, com dois campos a mais na mensagem: `file` e `folder`.
- Os arquivos reconhecidos ficam registrados em `watch_results/.wulabel-watch.json`, então reiniciar o serviço não faz reconhecê-los de novo; um arquivo alterado é reconhecido outra vez. As pastas de resultados do reconhecimento em lote do Wulabel são puladas automaticamente.
- Em `watch` no `GET /health` dá para ver quantos arquivos foram reconhecidos e qual foi o último.

## Retorno do campo

Quadros em que o modelo fica em dúvida (confiança entre `low` e `high`) são salvos em `reflux/` (no máximo um por stream a cada `interval` segundos).
De tempos em tempos, copie a pasta `reflux` de volta, clique em "Importar imagens de campo" na página "Implantar" do Wulabel, anote as imagens e treine de novo — o modelo fica mais preciso quanto mais você usa.

## Arquivos

```
model.onnx / model.json   modelo e classes
service.py                programa do serviço
config.json               configuração
alerts/                   capturas de alarmes
reflux/                   imagens de campo
watch_results/            capturas e planilha do modo pasta
logs/service.log          log
```
