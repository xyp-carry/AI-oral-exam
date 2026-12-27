# TTS package

## 本地默认配置

A、B、C 模式共用 `main.py` 的 TTS 流程。未绑定 TTS 时默认使用 Kokoro v1.1 中文版，
无需 API Key。已绑定的模型优先，云端报错时保留原服务的错误处理。
要将已绑定的考试切回本地默认值，向现有
`PUT /courses/{course_id}/exam_items/{exam_item_id}/agents` 提交
`{"tts_model_id": null}`。只省略该字段会保留原绑定。

### 安装和检查

在项目根目录执行。普通 `requirements.txt` 安装提供 CPU 推理。
以下第二条安装命令适用于本项目 WSL、Python 3.12、CUDA 12、cuDNN 9 环境，
安装同时支持 CPU 和 NVIDIA GPU 的版本。纯 CPU 环境跳过该行。

```bash
python -m pip install -r requirements.txt
python -m pip install 'sherpa-onnx==2.0.4+cuda12.cudnn9.onnxruntime1.28.2' -f https://k2-fsa.github.io/sherpa/onnx/cuda.html
mkdir -p models/tts
curl -fL https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_1.tar.bz2 -o models/tts/kokoro.tar.bz2
tar -xjf models/tts/kokoro.tar.bz2 -C models/tts
python -m tts.test --device auto
```

模型目录默认是 `models/tts/kokoro-multi-lang-v1_1`，也可通过服务端
`TTS_MODEL_DIR` 指向包含 `model.onnx`、`voices.bin` 和词典的目录。
模型文件不进 Git，运行时不联网下载。未绑定 TTS 且缺少模型或依赖时，
考试就绪检查返回 `TTS_MODEL_REQUIRED`。

`TTS_DEVICE` 控制未绑定时的设备。默认 `auto` 在安装 CUDA 版且 GPU 可用时优先使用 GPU，
无法初始化时回退到 CPU。`cpu` 固定使用 CPU，`cuda` 指定 NVIDIA GPU。
显式绑定的本地模型使用自身的 `params.device`。每个后端进程按设备复用独立的
TTS 子进程，隔离语音识别与合成使用的两套 ONNX Runtime。首次请求需加载模型。
同一设备的请求串行推理，逐句合成。长句每 120 个字符分段。

### 沿用现有模型接口

`GET /model_providers` 提供本地模板。以下请求体可用于 `POST /models/test` 或
`POST /models`，保存后用返回的 `model_id` 作为 `tts_model_id` 绑定。

```json
{
  "provider": "local",
  "provider_model_key": "kokoro-v1.1-zh",
  "model_type": "tts",
  "model_api_key": "",
  "params": {
    "device": "auto",
    "speaker": "58",
    "speech_rate": 0,
    "sample_rate": 24000
  }
}
```

本地的 `model_api_key` 可省略。`speaker` 是字符串编号，默认 `"58"`，
中文男声为 58–102，中文女声为 3–57，英文为 0–2。
`speech_rate` 从 -50 到 100，0 表示原速。每段返回与火山引擎默认格式相同的
24 kHz 单声道 PCM16LE。现有 `AudioNormalizer` 转为 32 kHz、40 ms 分片，
保留原有 Pipecat 输出和 WAV 录音流程。首段延迟取决于首句长度。

[模型和音色示例](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/kokoro-multi-lang-v1_1.html) ·
[sherpa-onnx 安装说明](https://k2-fsa.github.io/sherpa/onnx/python/install.html)

## Backend interface

- A backend yields AudioPayload objects. Add a provider by implementing TTSBackend.
- AudioNormalizer decodes PCM WAV, PCM16LE, or float32 PCM; mixes to mono, resamples, and emits PCM16LE chunks.
- TTSFrameProcessor consumes TTSSpeakFrame and sends OutputAudioRawFrame to the next Pipecat processor in utterance order.
- The output sample rate should match the selected transport. A local model can return AudioPayload, WAV/PCM bytes, a NumPy array, a Torch tensor, or an iterator of those. Use a custom converter for other formats.
- The MiniMax API key is read from settings or MINIMAX_API_KEY; no key is embedded in this package.

Example standalone construction:

    backend = create_tts_backend({"provider": "minimax", "sample_rate": 32000})
    processor = TTSFrameProcessor(backend, output_sample_rate=32000)

For a custom local model, pass a callable accepting TTSRequest as local_synthesizer. New provider formats should be handled inside their backend adapter or an added decoder, leaving the processor unchanged.

## Cloud model binding

C-mode loads its TTS backend from the exam item's bound model, as it does for
Agent models. Create a model through `POST /models` with
`provider="volcengine"`, `provider_model_key="seed-tts-2.0"`,
`model_type="tts"`, and a Volcengine API key. The default voice is
`zh_male_jieshuoxiaoming_uranus_bigtts` (解说小明 2.0). Set
`params.speaker` for another voice and `params.speech_rate` for speed
(an integer from -50 to 100; default 0). `params.sample_rate` controls the
source audio rate. Existing models with `voice_id` still work. The default
HTTP Chunked endpoint uses `model_api_key` as its API Key. Saved WebSocket
configurations continue to use their stored endpoint; an old-console
WebSocket configuration may also provide `params.app_id`.

Bind the returned `model_id` with
`PUT /courses/{course_id}/exam_items/{exam_item_id}/agents` using
`{"tts_model_id": "<model_id>"}`.
The TTS stream uses the saved model key and settings, so `DOUBAO_API_KEY` is
not needed for this path.


## Saved synthesis audio

The pipeline streams each TTSSpeakFrame to the caller and, after its synthesis
finishes successfully, saves one WAV file for that complete utterance under
`exam_records/<a|b|c>_mode/tts/<exam_id>/`. The WAV contains the 32 kHz mono
PCM sent to the transport. Failed or interrupted utterances are not saved.
The manual smoke test (`python -m tts.test`) also saves one uniquely named
WAV per run. Use `--output` to choose an unused path. For API tests, pass
`--provider volcengine` with `DOUBAO_API_KEY` or `--provider minimax` with
`MINIMAX_API_KEY` in the environment.
