# AI-oral-exam
# 🎙️ AI 口试系统

## 📋 项目预期模块

### 1️⃣ 人机交互模块
> **核心目标**：打通语音闭环，实现无障碍的人机语音交互功能。

*   支持语音输入与识别（ASR）
*   支持大模型文本生成回复
*   支持语音合成与播报（TTS）。未绑定 TTS 时默认使用[本地 Kokoro（GPU / CPU）](tts/README.md)，已绑定的 API 优先。

### 2️⃣ 数据整理模块
> **核心目标**：实现基于自定义材料的个性化测试与客观打分。

*   **规则解析**：支持上传考试规则文件，作为后续打分和控场的约束条件。
*   **资料解析**：支持上传同学的个性化资料（目前支持格式：**图片**、**文本报告**），并基于此生成针对性考题。

### 3️⃣ 多智能体协作模块
> **核心目标**：模拟真实考委会，通过多 LLM 协作完成“考”与“评”。

*   **面试官矩阵**：利用多个 LLM 组合扮演不同角色的考官（如主考官、专业追问官等），对同学进行交叉提问。
*   **评分委员会**：考试结束后，多智能体协同对同学的临场表现进行多维度打分与点评。
---

## HTTP 后端启动与部署

Python 后端使用 HTTP，不再读取 `cert.pem` / `key.pem`，已有证书文件无需删除。
安装依赖并完成数据库、模型配置后启动：

```bash
python main.py --host 127.0.0.1 --port 7860
```

本机接口地址为 `http://127.0.0.1:7860`。需要从其他机器或容器访问时，按网络环境使用
`--host 0.0.0.0`；浏览器应访问实际主机地址，不能使用 `0.0.0.0` 作为目标地址。
`--host` 同时用于 WebRTC 配置，在 ESP32 模式下按设备要求设置实际 IP。

### 方案一：本地 HTTP 联调

把 `.env.http.example` 中需要的配置合并进现有 `.env`，保留数据库和模型配置：

```dotenv
AUTH_COOKIE_SECURE=false
AUTH_COOKIE_SAMESITE=lax
CORS_ALLOW_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
```

前端可在 `http://localhost:5173` 请求 `http://localhost:7860`，也可两端都使用
`127.0.0.1`。不要混用这两个主机名，否则可能影响 Cookie。
跨端口请求需启用 `fetch` 的 `credentials: "include"` 或 Axios 的 `withCredentials: true`。
CORS 地址需包含实际协议、主机和端口，多项用逗号分隔，不支持携带 Cookie 时使用 `*`。

`AUTH_COOKIE_SECURE` 默认 `false`，`AUTH_COOKIE_SAMESITE` 默认 `lax`。
`none` 必须与 `AUTH_COOKIE_SECURE=true` 一起使用，否则启动时明确报错。
配置变更后重启后端，并重新登录。

### 方案二：已有 HTTPS 前端服务器转发到 HTTP 后端

```text
浏览器 --HTTPS--> 前端服务器/网关（使用已有证书）--HTTP--> Python 后端:7860
```

转发可以由现有前端服务器、网关、负载均衡或其他反向代理实现，不强制使用 Nginx。
让前端请求同源路径，例如 `/backend/login`；前端服务器去掉 `/backend` 前缀后，
将请求转发到 `http://127.0.0.1:7860/login`。同样转发考试、上传及 WebRTC 信令接口，
例如 `/backend/start`、`/backend/sessions/...`、`/backend/api/offer`、`/backend/file/...`。
保留请求方法、查询参数、请求体、Cookie 以及响应的 `Set-Cookie`，按文件大小设置上传限制。
前缀方案需要前端客户端支持配置请求基地址；预构建 `/client/` 页面不能假定自动支持该前缀。

浏览器端 API 基地址设为 `/backend`，不再直接请求 HTTP 后端地址。
此时后端仍使用 HTTP，但应配置：

```dotenv
AUTH_COOKIE_SECURE=true
AUTH_COOKIE_SAMESITE=lax
CORS_ALLOW_ORIGINS=https://exam.example.com
```

把示例域名替换为实际前端地址。真正跨站的 HTTPS API 部署可按需要改为 `none`，
仍受浏览器第三方 Cookie 策略约束。内部 HTTP 服务限制为仅前端服务器/网关可访问。

### 浏览器与语音功能的边界

- HTTPS 页面直接通过 `fetch` / Axios 访问远程 HTTP 后端仍会被混合内容规则拦截；
  给前端加载证书不会自动产生代理功能。
- 麦克风采集需要安全上下文。本机 `http://localhost` / 回环地址可用于开发，
  普通局域网 IP 或远程域名的 HTTP 页面不能保证语音口试可用，正式语音页面继续使用 HTTPS。
- HTTP 转发处理接口和 WebRTC 信令；WebRTC 媒体仍使用自身的加密传输，
  跨机器连接还需正确的 ICE/STUN/TURN 与网络连通性，不能只靠 HTTP 代理解决。
- 外部模型、TTS、Daily 的 HTTPS 地址，以及电话平台要求的公网 WSS 地址保留。
  后端的 `/ws` 可由网关通过内部 `ws://` 转发，公网 `wss://` 不要求 Python 加载证书。

参考：[麦克风安全上下文](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia)、
[Cookie 属性](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Set-Cookie)、
[混合内容](https://developer.mozilla.org/en-US/docs/Web/Security/Defenses/Mixed_content)。

### STT 分段转写日志

在现有 `.env` 中设置以下开关，重启后端后生效：

```dotenv
STT_LOG_TRANSCRIPTS=true
```

开启时，每个非空 STT 转写结果都会以 INFO 级别打印到后端终端，包含分段序号、
触发原因、是否最终段和识别文字。设为 `false` 或不配置时关闭。
该开关只控制 STT 分段转写日志，不影响识别结果传递，也不影响原有的本轮完整回答日志。

### C 模式修正文字回传

C 模式不再向前端发送 `answer_received`。每次回答片段分析成功后，
通过 WebRTC 发送以下消息，仅包含类型和本次片段修正后的文字：

```json
{"type": "userSpeakByAI", "text": "本次片段修正后的文字"}
```

该消息直接发送，不使用 `c-exam-event` 包装，不附带评分、判断理由或其他分析字段。
前端监听 `userSpeakByAI`，按接收顺序追加 `text`；它是本次片段的文字，不是累计回答。
分析失败或修正文字为空时不发送该消息。STT 日志开关不影响回传，B 模式保持原有行为。

### 考试异常取消与本地记录

B/C 模式的追问生成失败、题目输出异常、单题评价失败和总评生成失败，
统一执行与 `/close` 共用的取消处理：停止接收回答、保存本地记录、通知前端，
然后执行 `task.cancel()` 和 `task.cleanup()`。追问生成最多等待 60 秒。
`/close` 保持关闭当前用户在本进程内全部运行考试的行为，业务异常只取消当前考试。
正常淘汰候选追问时取消生成任务，不视为生成失败。

取消通知通过 WebRTC 的紧急消息发送，沿用现有包装：

```json
{
  "type": "c-exam-event",
  "mode": "C",
  "data": {
    "type": "cancelled",
    "exam_id": "考试ID",
    "event_id": "本次考试场次标识",
    "reason": "QUESTION_EVALUATION_FAILED",
    "message": "单题评价失败，考试已取消。",
    "exam_completed": false,
    "record_saved": true
  }
}
```

`reason` 包括 `FOLLOWUP_GENERATION_FAILED`、`QUESTION_OUTPUT_FAILED`、
`QUESTION_EVALUATION_FAILED`、`FINAL_REVIEW_FAILED` 和手动关闭的 `USER_CANCELLED`。
前端收到后应停止录音、禁用答题与提交、停止等待新题，展示取消原因，
并回传以下消息确认收到；重复的 `event_id` 应只处理一次：

```json
{"type":"cancelled_ack","data":{"exam_id":"考试ID","event_id":"原样回传收到的event_id"}}
```

后端最多等待 ACK 1 秒，未收到确认或连接已断开时仍继续关闭。
正常完成会等待总评生成结果，成功后发送正常结束事件；生成失败发送取消事件。
总评生成与保存分别处理，数据库保存失败不发送取消事件，保留本地总评并后台重试。

本地记录目录为 `exam_records/{b_mode|c_mode}/{exam_id}/{attempt_id}/`：

- `events.jsonl`：按顺序记录回答输入、模型结果、流程事件和异常。
- `snapshot.json`：题目、原始与修正回答、未提交缓冲、评价、分数变化、生成任务、总评及关闭原因。
- `audio/*.pcm`：已接收的考生音频及生成的播报音频，格式为 16 位小端 PCM；
  采样率、声道数和按接收顺序排列的文件区间记录在快照的 `audio_files` 中。

保存失败不触发考试取消。主目录写入失败会尝试系统临时目录下的 `oral_exam_records/`；
两处均不可写时保留内存数据供重试，取消通知的 `record_saved` 为 `false`。
清理不会用已清空的回答缓冲覆盖取消前的快照。

单元测试（外部模型、数据库和 Pipecat 边界使用模拟对象）：

```bash
python -m unittest discover -s tests -v
```

### HTTP 与语音联调验收

1. 启动后端，确认日志显示 `http://...:7860`，不再读取证书。
2. 打开 `http://127.0.0.1:7860/openapi.json`，确认返回 JSON。
3. 从前端登录，在浏览器 Network 中确认登录响应写入 Cookie，后续鉴权请求携带 Cookie。
4. 本地 HTTP 联调时确认允许的前端 Origin 能通过带凭据的 CORS 预检，未配置的 Origin 被拒绝。
5. HTTPS 部署时确认浏览器请求目标都是同源 HTTPS 路径，内部才转发 HTTP。
6. 在 localhost 或正式 HTTPS 页面授权麦克风，建立口试连接并检查音频收发。


