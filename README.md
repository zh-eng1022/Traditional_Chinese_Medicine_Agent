# 私人中医智能体（TCM AI Agent）

> 基于本地多模态大模型与混合检索 RAG 的中医健康信息咨询系统。

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Model](https://img.shields.io/badge/Model-LLaVA--Video--7B--Qwen2-6C63FF)](https://huggingface.co/lmms-lab/LLaVA-Video-7B-Qwen2)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

本项目支持文字健康咨询、舌象图片特征提取、多轮会话和知识库增强生成。系统将业务 API 与 GPU 模型推理解耦：FastAPI 业务后端负责图片校验、RAG 检索、上下文组织和会话持久化，独立的 LLaVA 服务负责本地多模态推理。

> [!IMPORTANT]
> 本项目仅提供健康信息和工程研究参考，不能替代执业医师的诊断与治疗。系统不应作确定性疾病诊断，也不应生成中药处方、药物剂量或疗效保证。出现急症信号、症状持续或加重时，应及时线下就医。

## 目录

- [项目简介](#项目简介)
- [已实现功能](#已实现功能)
- [系统架构](#系统架构)
- [一次请求如何完成](#一次请求如何完成)
- [RAG 检索流程](#rag-检索流程)
- [技术栈](#技术栈)
- [项目结构](#项目结构)
- [数据与知识库](#数据与知识库)
- [环境要求](#环境要求)
- [AutoDL 部署与启动](#autodl-部署与启动)
- [本地访问 AutoDL 页面](#本地访问-autodl-页面)
- [接口说明](#接口说明)
- [测试与评测](#测试与评测)
- [常见问题](#常见问题)
- [当前边界与后续方向](#当前边界与后续方向)

## 项目简介

系统面向中医健康教育与一般咨询场景，核心流程如下：

1. 用户输入症状或健康问题，也可以上传舌象图片；
2. 本地多模态模型提取舌质、舌体、舌苔和图片质量等可见特征；
3. RAG 从本地知识库中召回相关资料；
4. 系统结合本轮问题、舌象特征、历史对话、检索资料和安全规则生成回答；
5. SQLite 保存会话与消息，服务器文件系统保存经过校验的图片。

![项目界面示意](https://github.com/user-attachments/assets/6eb248e6-a98f-4a09-b042-ba82807d4ea7)

当前版本不调用 Qwen-VL-Max、Qwen-Turbo、Qwen-Plus 或其他商业大模型 API。视觉分析与最终文本生成均通过本地部署的 `lmms-lab/LLaVA-Video-7B-Qwen2` 完成。

## 已实现功能

| 功能 | 状态 | 说明 |
| --- | --- | --- |
| 文本健康咨询 | 已实现 | 支持中文症状描述和一般健康问题 |
| 舌象图片上传 | 已实现 | 支持 JPEG、PNG、WebP，并校验格式、大小和像素 |
| 舌象可见特征提取 | 已实现 | 描述舌质、舌体、齿痕、裂纹、舌苔和图片质量 |
| 多轮会话 | 已实现 | 从 SQLite 读取最近若干条消息作为上下文 |
| 多会话管理 | 已实现 | 支持创建会话、查询会话和读取历史消息 |
| 混合 RAG | 已实现 | BGE/FAISS 语义召回 + BM25 关键词召回 + RRF 融合 |
| Cross-Encoder 重排序 | 可选 | 默认关闭，可通过环境变量启用 |
| 资料引用 | 已实现 | 只返回回答中实际使用的 `[资料N]` |
| 本地 GPU 推理 | 已实现 | LLaVA 模型由独立服务加载并常驻显存 |
| 4/8 bit 量化 | 可选 | 需要与 CUDA 兼容的 `bitsandbytes` |
| 流式输出 | 未实现 | 当前等待整段文本生成完成后一次性返回 |
| 用户登录与鉴权 | 未实现 | 演示前端默认使用固定 `user_id=1` |
| MCP 协议 | 未实现 | `chat_routerMCP.py` 是历史文件名，当前不是 MCP Server |
| LangGraph 多智能体 | 未实现 | 当前是固定业务流程，不是多智能体工作流 |

## 系统架构

```mermaid
flowchart LR
    U[用户浏览器] -->|文字 / 舌象图片| F[HTML + JavaScript 前端<br/>端口 3000]
    F -->|multipart/form-data| B[FastAPI 业务后端<br/>端口 8000]
    B --> V[图片校验与规范化]
    B --> H[(SQLite<br/>会话与消息)]
    B --> R[RAG 检索器]
    R --> D[(Markdown 知识文档)]
    R --> FAISS[(FAISS 向量索引)]
    R --> BM25[BM25 关键词索引]
    B -->|HTTP /generate| M[LLaVA 本地模型服务<br/>端口 8001]
    M --> G[NVIDIA GPU]
    V --> M
    M -->|舌象特征 / 最终回答| B
    B -->|回答 + 引用| F
```

### 为什么拆分业务后端和模型服务

LLaVA 模型权重大、加载慢，并依赖特定版本的 PyTorch、CUDA 和 Transformers。拆分后可以：

- 让模型只在启动时加载一次；
- 让 `base`/`llava` 环境负责 GPU 推理，`tcm_agent` 环境负责业务和 RAG；
- 修改业务接口时不必重新加载模型；
- 独立监控和重启 GPU 推理进程；
- 在不改变前端和数据库的情况下替换模型。

业务后端通过 `http://127.0.0.1:8001/generate` 调用模型服务，模型端口只监听服务器本机。

## 一次请求如何完成

```mermaid
sequenceDiagram
    autonumber
    actor User as 用户
    participant Web as 前端 :3000
    participant API as 业务后端 :8000
    participant DB as SQLite
    participant RAG as 混合检索器
    participant Model as LLaVA 服务 :8001

    User->>Web: 输入症状，可选上传舌象图片
    Web->>API: POST /chat/send
    API->>DB: 查询或创建会话，读取最近消息
    opt 上传了图片
        API->>API: 校验格式、大小和分辨率
        API->>Model: 图片 + 特征提取提示词
        Model-->>API: 客观舌象特征
    end
    API->>RAG: 使用用户问题检索知识
    RAG-->>API: Top-K 知识块与来源
    API->>API: 组合安全规则、历史、资料、问题和舌象
    API->>Model: 完整咨询提示词
    Model-->>API: 健康咨询回答
    API->>DB: 保存用户消息和助手回答
    API-->>Web: answer + references + conversation_id
    Web-->>User: 展示回答和引用资料
```

没有上传图片时，系统跳过舌象特征提取，只调用一次模型生成最终回答；上传图片时，通常先调用一次模型分析舌象，再调用一次模型生成综合回答。

## RAG 检索流程

```mermaid
flowchart TD
    Q[用户问题] --> E[BGE-small-zh-v1.5<br/>生成查询向量]
    Q --> T[中文 unigram / bigram 分词]
    E --> F[FAISS 语义召回]
    T --> B[BM25 关键词召回]
    F --> R[RRF 融合排名]
    B --> R
    R --> C{启用 Cross-Encoder?}
    C -->|是| X[Cross-Encoder 重排序]
    C -->|否| K[直接截取 Top-K]
    X --> K
    K --> P[写入提示词并携带来源]
```

### 文档切块

`document_loader.py` 按 Markdown 二级标题拆分章节，再将长段落切成约 450 字的知识块，相邻块保留约 60 字重叠，减少关键信息在切分边界丢失的问题。

### 双路召回

- `BAAI/bge-small-zh-v1.5` 将知识块和查询转换为归一化向量，FAISS 使用 `IndexFlatL2` 查找语义相近内容；
- 中文 tokenizer 保留单字和相邻双字词组，例如“舌苔白腻”可产生“舌苔”“白腻”等 token，BM25 用于术语和关键词匹配；
- 两路结果通过 RRF 融合；可选 Cross-Encoder 对候选结果进一步打分，默认关闭。

### 索引不一致时自动降级

如果 FAISS 向量数量与当前知识块数量不一致，后端会提示：

```text
FAISS 索引有 4 条向量，但知识库有 17 个知识块；重建索引前暂时使用 BM25 检索
```

此时系统仍能工作，但只使用 BM25。重新构建索引并重启后端即可恢复混合检索。

## 技术栈

| 层级 | 技术 | 用途 |
| --- | --- | --- |
| 前端 | HTML5、原生 JavaScript、CSS、TailwindCSS CDN | 聊天界面、图片上传、会话编号保存 |
| 业务后端 | FastAPI、Uvicorn、Pydantic | HTTP 接口与请求校验 |
| 异步通信 | HTTPX、asyncio | 异步调用本地模型服务 |
| 数据库 | SQLite、SQLAlchemy | 会话与消息持久化 |
| 图片处理 | Pillow | 校验、EXIF 方向修正、RGB/JPEG 规范化 |
| 向量模型 | BAAI/bge-small-zh-v1.5 | 中文文本向量化 |
| 检索与排序 | FAISS CPU、BM25、RRF | 语义召回、关键词召回与融合 |
| 多模态模型 | LLaVA-Video-7B-Qwen2 | 舌象特征提取与回答生成 |
| 模型框架 | LLaVA-NeXT、PyTorch、Transformers | 本地 GPU 推理 |
| 部署环境 | Linux / AutoDL / NVIDIA GPU | 服务运行环境 |

## 项目结构

```text
Traditional_Chinese_Medicine_Agent/
├── frontend/                         # 浏览器前端
│   ├── index.html                    # 页面结构
│   ├── main.js                       # 发送消息、上传图片、展示回答
│   ├── config.js                     # 业务 API 地址
│   ├── utils.js                      # 消息组件、滚动、文本清理
│   └── styles.css                    # 页面样式
├── backend/
│   ├── main.py                       # FastAPI 业务后端入口
│   ├── config.py                     # 读取 .env 配置
│   ├── requirements.txt              # 业务后端依赖
│   ├── routers/chat_routerMCP.py     # 会话接口与业务流程编排
│   ├── models/
│   │   ├── chat_model.py             # 组合 RAG、历史和安全提示词
│   │   ├── vision_model.py           # 舌象可见特征提取提示词
│   │   └── local_model_client.py     # 调用本地 LLaVA HTTP 服务
│   ├── services/image_service.py     # 上传图片校验与规范化
│   ├── database/
│   │   ├── db_connection.py          # 数据库引擎和 Session
│   │   └── db_models.py              # Conversation / Message 表
│   ├── RAG/
│   │   ├── document_loader.py        # Markdown 读取与切块
│   │   ├── tokenizer.py              # 中文 unigram / bigram tokenizer
│   │   ├── bm25_retriever.py         # BM25 关键词检索
│   │   ├── index_builder.py          # 构建 BGE + FAISS 索引
│   │   ├── retriever.py              # 混合召回、RRF、可选重排序
│   │   ├── evaluate.py               # Recall / Hit Rate / MRR 评测
│   │   └── faiss_index_setup.py      # 兼容旧命令的构建入口
│   ├── data/
│   │   ├── knowledge/                # 知识文档、清单和评测集
│   │   ├── tongue_images/            # 实验图片
│   │   └── vision_model_few_shot.json# 历史实验数据，当前未读取
│   └── tests/test_rag_components.py  # RAG 组件测试
├── LLaVA-NeXT-main/
│   ├── local_api.py                  # 本项目的 LLaVA HTTP 服务封装
│   └── llava/                        # LLaVA-NeXT 第三方模型源码
├── faiss_index/
│   ├── TCM_index.faiss               # FAISS 向量索引
│   ├── TCM_docs.json                 # 构建新索引后生成
│   └── TCM_docs.pkl                  # 旧版兼容数据
├── user_uploaded_images/             # 运行时保存上传图片
├── notebooks/                        # 早期实验 Notebook
├── start_model_server.sh             # 启动模型服务 :8001
├── start_backend.sh                  # 启动业务后端 :8000
├── manage.sh                         # 一键启动、停止、状态和日志
├── .env.example                      # 环境变量模板
├── README.md
└── LICENSE
```

`LLaVA-NeXT-main/llava/` 主要是第三方开源框架代码。本项目直接相关的适配代码是 `LLaVA-NeXT-main/local_api.py`，不应将整个 LLaVA-NeXT 框架表述为自行实现。

## 数据与知识库

知识源清单位于 `backend/data/knowledge/manifest.json`。当前知识文档均为基于公开资料自主整理的项目摘要：

| 文档 | 主要内容 | 公开来源 |
| --- | --- | --- |
| 中国公民中医养生保健素养 | 饮食、起居、情志、运动和体质等健康教育 | 国家中医药管理局、原国家卫生计生委 |
| 中医养生保健服务边界 | 咨询安全边界、处方限制和就医提示 | 国家中医药管理局相关规范 |
| 基本公共卫生服务中的中医药健康管理 | 老年人和儿童等重点人群健康管理范围 | 国家卫生健康主管部门公开规范 |
| 舌象观察与采集规范 | 舌象图片采集、可见特征和术语边界 | 市场监管总局相关标准解读 |

每条记录包含原始来源链接、适用范围、适用人群、标签和使用说明。知识库不应提交受版权保护教材全文、诊疗病历或可识别个人身份的健康信息。

### 数据库模型

```mermaid
erDiagram
    CONVERSATION ||--o{ MESSAGE : contains
    CONVERSATION {
        int id PK
        string user_id
        datetime created_at
    }
    MESSAGE {
        int id PK
        int conversation_id FK
        string role
        text content
        string image_path
        datetime created_at
    }
```

图片本体保存在 `user_uploaded_images/`，SQLite 只保存图片路径。当前代码没有自动清理过期图片，生产使用前必须增加保存期限、访问权限和隐私治理策略。

## 环境要求

- Linux；
- Python 3.10；
- NVIDIA GPU 与兼容的 CUDA/PyTorch；
- 足够存放 LLaVA 权重和 SigLIP 视觉塔的数据盘；
- 推荐将模型服务与业务后端放在不同 Conda 环境。

| Conda 环境 | 负责内容 | 典型依赖 |
| --- | --- | --- |
| `base` 或 `llava` | LLaVA GPU 模型服务 | CUDA PyTorch、Transformers、Accelerate、LLaVA-NeXT |
| `tcm_agent` | FastAPI、SQLite、图片处理和 RAG | FastAPI、FAISS CPU、Sentence Transformers、SQLAlchemy |

模型环境名称不是强制的。如果模型在 `base` 中可以成功加载，将 `.env` 中的 `MODEL_CONDA_ENV` 设为 `base`；如果使用独立环境，则填写实际名称，例如 `llava`。

## AutoDL 部署与启动

以下示例假设项目位于 `/root/autodl-tmp/Traditional_Chinese_Medicine_Agent`。

### 1. 将缓存放到数据盘

```bash
mkdir -p /root/autodl-tmp/huggingface
mkdir -p /root/autodl-tmp/pip-cache

export HF_HOME=/root/autodl-tmp/huggingface
export HF_HUB_CACHE=/root/autodl-tmp/huggingface/hub
export PIP_CACHE_DIR=/root/autodl-tmp/pip-cache
```

### 2. 创建业务后端环境

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda create -n tcm_agent python=3.10 -y
conda activate tcm_agent

cd /root/autodl-tmp/Traditional_Chinese_Medicine_Agent
```

RAG 默认使用 CPU。为避免 `sentence-transformers` 自动下载体积很大的 CUDA PyTorch，可先安装 CPU 版 PyTorch：

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r backend/requirements.txt
```

如果镜像源找不到 `faiss`，正确的安装名是：

```bash
python -m pip install "numpy<2" "faiss-cpu==1.7.4"
```

验证：

```bash
python -c "import fastapi, sqlalchemy, faiss, sentence_transformers, dotenv, PIL; print('后端依赖正常')"
```

### 3. 准备模型环境

如果 AutoDL 的 `base` 已经可以加载 LLaVA，可以直接复用；否则建议创建独立环境：

```bash
conda create -n llava python=3.10 -y
conda activate llava

cd /root/autodl-tmp/Traditional_Chinese_Medicine_Agent/LLaVA-NeXT-main
python -m pip install -e .
python -m pip install accelerate==0.29.3
```

不同 LLaVA-NeXT 版本对 PyTorch、Transformers 和 Accelerate 的要求可能不同，应优先遵循目录中的 `pyproject.toml` 与 `requirements.txt`，不要在已能工作的环境中盲目升级核心依赖。

### 4. 配置 `.env`

```bash
cd /root/autodl-tmp/Traditional_Chinese_Medicine_Agent
cp .env.example .env
vi .env
```

关键配置示例：

```env
MODEL_CONDA_ENV=base
BACKEND_CONDA_ENV=tcm_agent
BACKEND_PORT=8000
FRONTEND_PORT=3000
LOCAL_MODEL_PORT=8001

DATABASE_URL=sqlite:///./tcm_agent.db
LOCAL_MODEL_BASE_URL=http://127.0.0.1:8001
LOCAL_MODEL_NAME=lmms-lab/LLaVA-Video-7B-Qwen2
LOCAL_MODEL_TIMEOUT=180

HF_HOME=/root/autodl-tmp/huggingface
HF_HUB_CACHE=/root/autodl-tmp/huggingface/hub
LOCAL_MODEL_PATH=/root/autodl-tmp/huggingface/hub/models--lmms-lab--LLaVA-Video-7B-Qwen2/snapshots/<snapshot-id>

LOCAL_MODEL_ARCH=llava_qwen
LOCAL_MODEL_CONV_MODE=qwen_1_5
LOCAL_MODEL_ATTN=sdpa
LOCAL_MODEL_LOAD_4BIT=false
LOCAL_MODEL_LOAD_8BIT=false

RAG_MODEL_NAME=BAAI/bge-small-zh-v1.5
RAG_DEVICE=cpu
RAG_RERANKER_DEVICE=cpu
```

查询真实模型 snapshot：

```bash
find /root/autodl-tmp/huggingface/hub/models--lmms-lab--LLaVA-Video-7B-Qwen2/snapshots \
  -mindepth 1 -maxdepth 1 -type d
```

`LOCAL_MODEL_PATH` 应填写包含配置、tokenizer 和完整权重分片的 snapshot 目录。只有 `.incomplete` 文件不代表模型已经下载完成。

### 5. 构建知识索引

首次启动或修改知识文档后执行：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate tcm_agent

cd /root/autodl-tmp/Traditional_Chinese_Medicine_Agent
set -a
source .env
set +a

python -m backend.RAG.index_builder
```

正常情况下会生成：

```text
faiss_index/TCM_index.faiss
faiss_index/TCM_docs.json
```

### 6. 手动启动三个服务

第一次运行建议分别使用三个终端，便于观察日志。

#### 终端一：模型服务

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate base  # 或实际模型环境

cd /root/autodl-tmp/Traditional_Chinese_Medicine_Agent
set -a
source .env
set +a

bash start_model_server.sh
```

模型加载完成后测试：

```bash
curl http://127.0.0.1:8001/health
```

预期返回 `status: ready`。不要运行 `LLaVA-NeXT-main/main.py`，该文件是上游视频示例，可能尝试读取不存在的演示视频；项目服务入口是 `local_api.py`，应通过 `start_model_server.sh` 启动。

#### 终端二：业务后端

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate tcm_agent

cd /root/autodl-tmp/Traditional_Chinese_Medicine_Agent
set -a
source .env
set +a

bash start_backend.sh
```

验证：

```bash
curl http://127.0.0.1:8000/
```

预期返回：

```json
{"message":"TCM is running !"}
```

#### 终端三：前端

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate tcm_agent

cd /root/autodl-tmp/Traditional_Chinese_Medicine_Agent
python -m http.server 3000 --directory frontend --bind 127.0.0.1
```

### 7. 一键管理

手动启动验证成功后，可以使用：

```bash
bash manage.sh start
bash manage.sh status
bash manage.sh logs model
bash manage.sh logs backend
bash manage.sh logs frontend
bash manage.sh stop
```

`manage.sh` 按模型服务 → 业务后端 → 前端的顺序启动，PID 保存到 `.run/`，日志保存到 `logs/`。使用前必须确保 `.env` 中的环境名正确。

## 本地访问 AutoDL 页面

前端默认访问本机 `127.0.0.1:8000`，推荐使用 SSH 端口转发。在自己的电脑终端中，根据 AutoDL 控制台给出的 SSH 信息执行：

```bash
ssh -N -p <SSH端口> \
  -L 3000:127.0.0.1:3000 \
  -L 8000:127.0.0.1:8000 \
  root@<AutoDL登录地址>
```

Windows PowerShell 可以写成一行：

```powershell
ssh -N -p <SSH端口> -L 3000:127.0.0.1:3000 -L 8000:127.0.0.1:8000 root@<AutoDL登录地址>
```

输入密码后保持终端运行，在本地浏览器访问：

```text
http://127.0.0.1:3000
```

只需转发 `3000` 和 `8000`。模型服务 `8001` 由服务器内部的业务后端调用，不需要暴露到本地。不要把 SSH 密码写在命令末尾或提交到仓库。

## 接口说明

业务后端启动后可访问 Swagger：

```text
http://127.0.0.1:8000/docs
```

### 业务接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/` | 后端存活检查 |
| `GET` | `/config` | 查看当前模型端点和风险提示 |
| `POST` | `/chat/conversations` | 创建新会话，表单字段 `user_id` |
| `GET` | `/chat/conversations?user_id=1` | 查询用户会话列表 |
| `GET` | `/chat/conversations/{id}/messages?user_id=1` | 查询会话消息 |
| `POST` | `/chat/send` | 发送文字和/或图片 |

`POST /chat/send` 使用 `multipart/form-data`：

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `user_input` | string | 否 | 未上传图片时必须提供 |
| `tongue_image` | file | 否 | 未输入文字时必须提供 |
| `user_id` | string | 否 | 默认 `1` |
| `conversation_id` | integer | 否 | 不传时使用最近会话或创建会话 |

命令行测试：

```bash
curl --max-time 240 -X POST http://127.0.0.1:8000/chat/send \
  -F "user_input=最近睡眠不好，还容易口干" \
  -F "user_id=1"
```

携带图片：

```bash
curl --max-time 240 -X POST http://127.0.0.1:8000/chat/send \
  -F "user_input=请描述图片中可见的舌象特征" \
  -F "user_id=1" \
  -F "tongue_image=@/absolute/path/to/tongue.jpg"
```

### 模型服务接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | 模型加载状态和量化方式 |
| `POST` | `/generate` | 接收提示词和可选 Base64 图片并生成文本 |

模型服务通过 `asyncio.Lock` 串行处理生成请求，避免多个请求同时占用显存导致 GPU OOM。

## 测试与评测

### RAG 单元测试

```bash
conda activate tcm_agent
cd /root/autodl-tmp/Traditional_Chinese_Medicine_Agent
python -m unittest backend.tests.test_rag_components
```

当前测试覆盖中文 tokenizer、BM25 排序、知识文档切块、知识块 ID 唯一性和来源链接完整性。

### 检索评测

```bash
python -m backend.RAG.evaluate -k 3
```

输出 `recall@3`、`hit_rate@3`、`mrr` 和平均检索耗时。评测集位于 `backend/data/knowledge/evaluation/retrieval_eval.jsonl`。当前评测用于工程回归，不能证明医学效果或临床有效性。

## 常见问题

### `No module named 'faiss'`

导入名是 `faiss`，PyPI 安装名是 `faiss-cpu`：

```bash
python -m pip install "numpy<2" "faiss-cpu==1.7.4"
```

### 安装 Sentence Transformers 时下载大量 CUDA 包

先在后端环境安装 CPU PyTorch：

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install sentence-transformers==2.7.0
```

LLaVA 的 GPU PyTorch 保留在模型环境中。

### `low_cpu_mem_usage=True ... requires Accelerate`

在模型环境安装：

```bash
python -m pip install accelerate==0.29.3
```

### `address already in use ('127.0.0.1', 8001)`

说明已有模型服务占用端口：

```bash
curl http://127.0.0.1:8001/health
ss -ltnp | grep ':8001'
```

如果 `/health` 返回 `ready`，直接复用，不要重复启动。

### 模型权重目录只有几 MB

Hugging Face snapshot 通常包含指向 `blobs/` 的软链接。检查解析软链接后的文件：

```bash
du -shL "$LOCAL_MODEL_PATH"
find -L "$LOCAL_MODEL_PATH" -maxdepth 1 -type f \
  \( -name "*.safetensors" -o -name "*.bin" -o -name "*.index.json" \) \
  -printf "%f %s bytes\n" | sort
```

名称以 `.incomplete` 结尾的 blob 是未完成下载，不能作为完整权重。

### 页面发送后暂时没有回答

当前不是流式输出，模型生成完毕后页面才会一次性显示回答。可绕过前端测试：

```bash
curl --max-time 240 -X POST http://127.0.0.1:8000/chat/send \
  -F "user_input=你好" \
  -F "user_id=1"
```

同时可用 `nvidia-smi` 查看 GPU 是否正在推理。

### `Please install pyav` 或 `OpenCLIP not installed`

如果项目只处理图片且使用 SigLIP，这两条通常是可选功能提示。应以之后是否出现实际 Traceback 为准。

### 系统盘空间不足

将 Hugging Face 和 pip 缓存放到 `/root/autodl-tmp`。失败的 pip 下载可能在 `/tmp/pip-*` 和 `/root/.cache/pip` 留下缓存。清理前先确认没有安装进程，且不要删除正在使用的模型目录或 Conda 环境。

## 当前边界与后续方向

### 当前边界

- 这是健康信息咨询项目，不是经过临床验证的医疗器械；
- 舌象受光照、相机白平衡、拍摄角度和饮食染色影响；
- 当前默认用户 ID 为 `1`，缺少真实身份认证和权限隔离；
- SQLite 适合单机演示，不适合高并发生产部署；
- 模型请求串行执行，优先保证显存稳定性，不追求高吞吐；
- 前端未实现流式输出、会话侧边栏和完整错误状态；
- `vision_model_few_shot.json` 是历史实验数据，当前流程没有加载；
- 文件名 `chat_routerMCP.py` 不代表已经实现 MCP。

### 可继续改进

1. 增加 JWT 登录、用户隔离和会话权限校验；
2. 为上传图片增加加密存储、访问控制和自动过期清理；
3. 引入 SSE 或 WebSocket，实现流式回答；
4. 扩充经审核的知识文档和检索评测集；
5. 增加回答引用正确性和医疗安全性测试；
6. 增加危险症状规则或专门的安全分类器；
7. 使用 PostgreSQL、对象存储和反向代理完善部署；
8. 有明确工具调用需求时再引入 MCP，有复杂分工需求时再引入多智能体。

## 安全与隐私

- 不要提交 `.env`、SSH 密码、访问令牌或真实用户健康数据；
- 不要把用户上传图片直接作为公开测试数据；
- 生产部署必须限制文件类型、文件大小、请求频率和跨域来源；
- 模型输出必须保留风险提示，不应包装为确定性诊断；
- 对真实用户开放前，应完成隐私合规、安全测试和专业审核。

## License

本项目采用 [MIT License](LICENSE)。第三方模型、模型权重、知识来源与 LLaVA-NeXT 代码分别遵循其各自许可证和使用条款。

## 作者

- 开发者：李新蕊 Summer
- GitHub：<https://github.com/releerr/Traditional_Chinese_Medicine_Agent>
- 邮箱：<releehi@163.com>
