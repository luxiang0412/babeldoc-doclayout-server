# BabelDOC DocLayout Server

DocLayout-YOLO FastAPI 后端服务，为 BabelDOC 提供文档布局分析 RPC 服务。

## 功能

- 基于 DocLayout-YOLO 的文档布局检测
- FastAPI + MessagePack RPC 接口
- CUDA GPU 加速推理
- 支持并发请求

## 安装

```bash
# 安装依赖
uv sync

# 或使用 pip
pip install -e .
```

## 使用

### 启动服务器

```bash
# 设置环境变量
export DOCLAYOUT_MODEL_PATH=/path/to/model.pt
export DOCLAYOUT_DEVICE=cuda:0

# 启动服务
uv run python main.py
```

或使用 `.env` 文件：

```bash
# .env
DOCLAYOUT_MODEL_PATH=/path/to/model.pt
DOCLAYOUT_DEVICE=cuda:0
```

### 与 BabelDOC 配合使用

```bash
babeldoc --rpc-doclayout http://localhost:8000 input.pdf
```

## 环境变量

| 变量 | 描述 | 默认值 |
|------|------|--------|
| `DOCLAYOUT_HOST` | 服务器地址 | `0.0.0.0` |
| `DOCLAYOUT_PORT` | 端口 | `8000` |
| `DOCLAYOUT_MODEL_PATH` | 模型文件路径 | (必需) |
| `DOCLAYOUT_DEVICE` | 推理设备 | `cuda:0` |
| `DOCLAYOUT_CONF_THRESHOLD` | 置信度阈值 | `0.2` |

## API 端点

### GET /health

健康检查端点。

```bash
curl http://localhost:8000/health
# {"status":"healthy"}
```

### POST /inference

文档布局推理端点。

**请求：**
- Content-Type: `application/msgpack`
- Body (MessagePack 编码):
  ```python
  {
      "image": [jpeg_bytes, ...],  # JPEG 编码的图片列表
      "imgsz": 800                 # 图片尺寸
  }
  ```

**响应：**
- Content-Type: `application/msgpack`
- Body (MessagePack 编码):
  ```python
  [
      {
          "boxes": [
              {"xyxy": [x1, y1, x2, y2], "conf": 0.95, "cls": 0},
              ...
          ],
          "names": {"0": "title", "1": "plain text", ...}
      }
  ]
  ```

## 项目结构

```
.
├── main.py              # FastAPI 应用入口
├── pyproject.toml       # 项目配置
└── server/
    ├── __init__.py
    ├── config.py        # 配置管理
    ├── model_manager.py # 模型加载和推理
    └── routes.py        # API 路由
```

## License

MIT
