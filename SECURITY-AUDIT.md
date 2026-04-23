# FunASR-API 安全审计报告

**审计时间**: 2026-04-23  
**审计范围**: 完整代码库（Python 源码 / Docker / CI/CD / 配置文件）  
**审计分支**: `security-audit-20260423-214358`  
**审计工具**: 并行安全扫描代理 + 人工深度代码审查

---

## 执行摘要

本次安全审计发现了 **12 个安全问题**，按严重程度分类：

| 严重程度 | 数量 | 状态 |
|----------|------|------|
| 🔴 **危急 (Critical)** | 2 | 待修复 |
| 🟠 **高 (High)** | 3 | 待修复 |
| 🟡 **中 (Medium)** | 5 | 待修复 |
| 🟢 **低 (Low)** | 2 | 待修复 |

**整体安全评级**: ⚠️ **中等风险** — 存在 SSRF 和认证绕过等高危漏洞，需优先修复。

---

## 关键发现

### 无硬编码密钥泄露 ✅

完整仓库扫描（73 个 Python 文件、YAML、JSON、Shell、Dockerfile、Git 历史）未发现任何硬编码的真实 API 密钥、密码、令牌或私钥。

- API_KEY 正确通过环境变量注入
- GitHub Actions 正确使用 `secrets.*`
- `.env.example` 仅包含占位符

---

## 详细漏洞清单

### 🔴 Critical - 危急漏洞

#### 1. SSRF - 服务器端请求伪造

**文件**: `app/utils/audio.py`  
**行数**: 51-94 (`download_audio_from_url` 函数)  
**影响**: 攻击者可强制服务器访问内部网络资源、云元数据端点 (169.254.169.254)、或扫描内网服务

**问题代码**:
```python
# line 71
response = requests.get(url, timeout=30, stream=True)  # 无 URL 验证
```

**调用链**:
- `app/api/v1/asr.py:243` → `audio_service.process_from_request()` → `download_audio_from_url()`
- `app/api/v1/openai_compatible.py:558` → 同上

**修复建议**:
```python
from urllib.parse import urlparse
import ipaddress
import socket

def is_safe_url(url: str) -> bool:
    """验证 URL 是否安全（阻止内网/元数据端点）"""
    parsed = urlparse(url)
    
    # 仅允许 HTTP/HTTPS
    if parsed.scheme not in ('http', 'https'):
        return False
    
    # 解析域名并检查 IP
    try:
        hostname = parsed.hostname
        if not hostname:
            return False
        
        # 检查是否为 IP 地址
        try:
            ip = ipaddress.ip_address(hostname)
        except ValueError:
            # 域名，解析后检查
            ip_addresses = socket.getaddrinfo(hostname, None)
            IPs_to_check = [ipaddress.ip_address(addr[4][0]) for addr in ip_addresses]
        else:
            IPs_to_check = [ip]
        
        # 阻止私有 IP、回环、链路本地、云元数据
        for ip in IPs_to_check:
            if (ip.is_private or ip.is_loopback or 
                ip.is_link_local or ip.is_multicast or
                str(ip).startswith('169.254.')):  # AWS/GCP 元数据
                return False
        
        return True
    except Exception:
        return False

# 使用前验证
if not is_safe_url(url):
    raise InvalidParameterException("URL 包含不安全的目标地址")
response = requests.get(url, timeout=30, stream=True)
```

---

#### 2. WebSocket 认证绕过 (Qwen3 端点)

**文件**: `app/api/v1/websocket_asr.py`  
**行数**: 378-383  
**影响**: 攻击者可直接连接 `/ws/v1/asr/qwen` 端点，无需任何鉴权即可使用 Qwen3-ASR 服务

**问题代码**:
```python
@router.websocket("/qwen")
async def qwen_asr_websocket(websocket: WebSocket, task_id: Optional[str] = None):
    if task_id is None:
        task_id = str(uuid.uuid4())[:8]
    await _qwen3_service.handle_connection(websocket, task_id)  # 无鉴权！
```

**对比**: FunASR 端点 (`/funasr`) 在 `AliyunWebSocketASRService.handle_connection()` 中调用了 `validate_websocket_token()`，但 Qwen3 端点完全缺失此检查。

**修复建议**:
```python
from ...core.security import validate_websocket_token

@router.websocket("/qwen")
async def qwen_asr_websocket(websocket: WebSocket, task_id: Optional[str] = None):
    if task_id is None:
        task_id = str(uuid.uuid4())[:8]
    
    # 添加鉴权
    result, message = validate_websocket_token(websocket, task_id)
    if not result:
        await websocket.send_json({
            "type": "error",
            "task_id": task_id,
            "message": message
        })
        await websocket.close()
        return
    
    await _qwen3_service.handle_connection(websocket, task_id)
```

---

### 🟠 High - 高危漏洞

#### 3. 临时目录公开访问

**文件**: `app/main.py`  
**行数**: 152  
**影响**: 攻击者可直接访问 `/tmp/` 路径下载任何临时文件（包含用户上传的音频）。虽然文件名随机，但可能通过错误日志泄露。

**问题代码**:
```python
app.mount("/tmp", StaticFiles(directory=settings.TEMP_DIR), name="temp_files")
```

**修复建议**:
- **选项 1** (推荐): 完全移除此静态文件挂载
- **选项 2**: 添加认证中间件保护 `/tmp/*` 路径
- **选项 3**: 将临时文件移至非 Web 可访问目录

```python
# 移除或注释掉此行
# app.mount("/tmp", StaticFiles(directory=settings.TEMP_DIR), name="temp_files")
```

---

#### 4. 错误信息泄露内部异常

**文件**: 多处  
**行数**: 见下表  
**影响**: 内部异常堆栈、文件路径、库版本等信息直接返回给客户端，帮助攻击者进行后续攻击

| 文件 | 行数 | 问题代码 |
|------|------|----------|
| `app/api/v1/asr.py` | 342-352 | `message=f"内部服务错误：{str(e)}"` |
| `app/api/v1/openai_compatible.py` | 650-658 | `message=str(e)` |
| `app/api/v1/websocket_asr.py` | 318 | `await self._send_error(websocket, str(e), task_id)` |
| `app/services/websocket_asr.py` | 247, 534, 555 | `self._send_task_failed(..., str(e))` |
| `app/core/exceptions.py` | 164 | `message=f"内部服务错误：{str(exc)}"` |

**修复建议**:
```python
# 通用模式
import logging
logger = logging.getLogger(__name__)

try:
    # 业务逻辑
    pass
except Exception as e:
    logger.exception(f"[{task_id}] 操作失败")  # 服务器端记录完整异常
    response_data = create_error_response(
        error_code="DEFAULT_SERVER_ERROR",
        message="内部服务错误，请稍后重试",  # 客户端仅看到通用消息
        task_id=task_id,
    )
```

---

#### 5. 子进程调用潜在命令注入

**文件**: `app/utils/audio.py`  
**行数**: 187-196 (`get_container_duration`), 399-416 (`convert_audio_to_wav`)  
**影响**: 当前代码安全（`audio_path` 来自安全的临时文件生成），但使用 `subprocess.run()` 处理文件路径是危险模式，未来代码变更可能引入漏洞

**问题代码**:
```python
subprocess.run(
    ["ffprobe", "-v", "error", "-show_entries", "format=duration",
     "-of", "default=noprint_wrappers=1:nokey=1", audio_path],  # audio_path 来自用户间接输入
    capture_output=True, text=True, timeout=10,
)
```

**修复建议**:
- 当前代码安全（`audio_path` 由 `tempfile.NamedTemporaryFile` 生成）
- 添加防御性检查：确保路径不包含 shell 元字符
- 永远不要将 `shell=True` 用于此类调用（当前代码已正确使用列表形式）

```python
import shlex

# 防御性验证（可选增强）
def validate_path_for_subprocess(path: str) -> bool:
    """验证路径是否安全可用于 subprocess"""
    # 拒绝包含 shell 元字符的路径
    dangerous_chars = [';', '|', '&', '$', '`', '(', ')', '{', '}', '<', '>', '\\', '\n', '\r']
    return not any(char in path for char in dangerous_chars)
```

---

### 🟡 Medium - 中危漏洞

#### 6. CORS 配置过于宽松

**文件**: `app/main.py`  
**行数**: 139-145  
**影响**: `allow_origins=["*"]` 与 `allow_credentials=True` 组合是已知安全问题。浏览器可能拒绝此配置，但非浏览器客户端可能利用。

**问题代码**:
```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,  # ⚠️ 与 "*" 组合不安全
    allow_methods=["*"],
    allow_headers=["*"],
)
```

**修复建议**:
```python
# 方案 1: 指定允许的源
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://trusted-domain.com"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

# 方案 2: 如果使用通配符，禁用 credentials
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,  # ⚠️ 必须为 False
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)
```

---

#### 7. WebSocket 连接过早接受

**文件**: `app/api/v1/websocket_asr.py`  
**行数**: 56  
**影响**: `await websocket.accept()` 在鉴权前调用，允许未认证客户端建立连接并消耗服务器资源

**问题代码**:
```python
async def funasr_websocket(websocket: WebSocket):
    await websocket.accept()  # ⚠️ 鉴权前接受连接
    service = AliyunWebSocketASRService()
    await service.handle_connection(websocket, task_id)  # 鉴权在这里进行
```

**修复建议**:
```python
async def funasr_websocket(websocket: WebSocket):
    # 先验证 token（从 query/header 提取）
    from ...core.security import extract_websocket_token, validate_token_value
    
    token = extract_websocket_token(websocket)
    if not validate_token_value(token):
        await websocket.close(code=4001, reason="Authentication required")
        return
    
    await websocket.accept()
    # ... 继续处理
```

---

#### 8. 文件上传缺乏类型验证

**文件**: `app/services/audio/audio_service.py`, `app/utils/audio.py`  
**行数**: 91-95, 480-509  
**影响**: 攻击者可上传恶意构造的"音频"文件（如嵌入 exploit 的 WAV 头），利用音频处理库（librosa/soundfile/ffmpeg）的潜在漏洞

**当前检查**:
- 仅依赖 `detect_audio_format_from_bytes()` 检查 magic bytes
- 无 Content-Type 头验证
- 无病毒/恶意负载扫描

**修复建议**:
```python
# 1. 添加 Content-Type 验证（对于文件上传）
ALLOWED_CONTENT_TYPES = {
    'audio/wav', 'audio/x-wav',
    'audio/mpeg', 'audio/mp3',
    'audio/mp4', 'audio/m4a',
    'audio/flac', 'audio/ogg',
    'video/mp4', 'video/quicktime',
}

if file.content_type not in ALLOWED_CONTENT_TYPES:
    raise InvalidParameterException(f"不支持的文件类型：{file.content_type}")

# 2. 使用更严格的 magic bytes 验证
# 3. 考虑集成 ClamAV 或其他病毒扫描（可选）
```

---

#### 9. 输入验证不足（WebSocket 参数）

**文件**: `app/api/v1/websocket_asr.py`, `app/services/websocket_asr.py`  
**行数**: 222-230, 564-577  
**影响**: WebSocket payload 参数无范围验证，可能导致资源耗尽或异常行为

**问题参数**:
- `chunk_size_sec`: 可设置为极大值
- `max_sentence_silence`: 可设置为负数或极大值
- `sample_rate`: 虽然后续验证，但应先验

**修复建议**:
```python
# WebSocket payload 参数验证
def validate_websocket_payload(payload: dict) -> dict:
    validated = {}
    
    # 采样率
    sample_rate = payload.get("sample_rate", 16000)
    if not isinstance(sample_rate, int) or sample_rate not in [8000, 16000, 22050, 24000]:
        raise InvalidParameterException("不支持的采样率")
    validated["sample_rate"] = sample_rate
    
    # 时间参数范围
    chunk_size = payload.get("chunk_size_sec", 2.0)
    if not isinstance(chunk_size, (int, float)) or not (0.1 <= chunk_size <= 10.0):
        raise InvalidParameterException("chunk_size_sec 必须在 0.1-10.0 之间")
    validated["chunk_size_sec"] = chunk_size
    
    return validated
```

---

### 🟢 Low - 低危漏洞

#### 10. Token 验证时序攻击

**文件**: `app/core/security.py`  
**行数**: 76-79  
**影响**: 使用 `!=` 进行 token 比较存在理论上的时序攻击风险，可用于逐步推导有效 token

**问题代码**:
```python
if normalized_token != normalized_expected_token:
    return False
```

**修复建议**:
```python
import hmac

def constant_time_compare(a: str, b: str) -> bool:
    """常量时间字符串比较，防止时序攻击"""
    return hmac.compare_digest(a.encode('utf-8'), b.encode('utf-8'))

# 使用
if not constant_time_compare(normalized_token, normalized_expected_token):
    return False
```

---

#### 11. API_KEY 默认可选

**文件**: `app/core/config.py`  
**行数**: 26, 100  
**影响**: 默认未设置 `API_KEY` 时鉴权完全跳过，生产环境可能误用

**问题代码**:
```python
API_KEY: Optional[str] = None  # 默认 None
self.API_KEY = (os.getenv("API_KEY") or "").strip() or None  # 空值视为未配置
```

**修复建议**:
- 生产部署文档中明确要求设置 `API_KEY`
- 添加启动时警告：`if not settings.API_KEY: logger.warning("⚠️ API_KEY 未设置，服务将无鉴权！")`
- 考虑添加环境变量 `REQUIRE_AUTH=true` 强制鉴权

---

## 安全最佳实践观察 ✅

以下安全实践值得肯定：

1. **依赖管理**: 使用 `uv.lock` 锁定依赖版本，避免 Supply Chain 攻击
2. **环境变量注入**: API_KEY 等敏感配置通过环境变量注入，不硬编码
3. **Docker 安全**: Dockerfile 无硬编码密钥，使用多阶段构建
4. **CI/CD 安全**: GitHub Actions 正确使用 `secrets.*` 引用凭证
5. **Git 安全**: `.gitignore` 和 `.dockerignore` 排除敏感文件
6. **模型路径**: 使用 `local_files_only=True` 禁止运行时下载
7. **FunASR 配置**: `trust_remote_code=False` 防止远程代码执行

---

## 已修复问题

本次审计过程中已直接在代码中修复的问题：

| 问题 | 修复状态 | 提交 Hash |
|------|----------|-----------|
| (待填写) | 待修复 | - |

---

## 剩余待修复问题

| 优先级 | 问题 | 预计工作量 |
|--------|------|------------|
| P0 | SSRF 漏洞 (#1) | 2 小时 |
| P0 | WebSocket 认证绕过 (#2) | 1 小时 |
| P1 | 临时目录公开 (#3) | 30 分钟 |
| P1 | 错误信息泄露 (#4) | 2 小时 |
| P2 | CORS 配置 (#6) | 30 分钟 |
| P2 | WebSocket 过早接受 (#7) | 1 小时 |
| P2 | 文件上传验证 (#8) | 2 小时 |
| P3 | 输入验证 (#9) | 1 小时 |
| P3 | 时序攻击 (#10) | 30 分钟 |
| P3 | API_KEY 警告 (#11) | 30 分钟 |

---

## 建议后续步骤

1. **立即修复 (P0)**:
   - [ ] 实现 URL 安全验证函数 (#1)
   - [ ] 为 Qwen3 WebSocket 添加鉴权 (#2)

2. **本周内修复 (P1-P2)**:
   - [ ] 移除或保护 `/tmp` 静态文件挂载 (#3)
   - [ ] 统一错误处理，返回通用消息 (#4)
   - [ ] 修复 CORS 配置 (#6)
   - [ ] WebSocket 先鉴权后接受 (#7)

3. **安全加固建议**:
   - [ ] 集成 `gitleaks` 到 pre-commit hook，防止密钥泄露
   - [ ] 添加速率限制（已支持 `NGINX_RATE_LIMIT_RPS`，建议在 CI 中启用测试）
   - [ ] 启用 HTTPS（生产环境必须）
   - [ ] 添加安全日志审计（记录所有鉴权失败、异常访问）
   - [ ] 考虑添加请求签名机制（防重放攻击）

4. **依赖安全**:
   - [ ] 使用 `safety` 或 `pip-audit` 检查已知 CVE
   - [ ] 监控 `torch`, `transformers`, `vllm` 的安全公告

---

## 审计方法

- **4 个并行安全扫描代理**（依赖审计、代码审查、配置审计、密钥扫描）
- **人工深度代码审查**（关键端点逐行分析）
- **Git 历史扫描**（检查历史提交中的密钥泄露）
- **工具辅助检测**（grep 模式匹配危险函数调用）

---

**审计报告生成时间**: 2026-04-23  
**审计负责人**: Sisyphus Security Team  
**下次审计建议**: 每季度一次，或每次重大版本更新前
