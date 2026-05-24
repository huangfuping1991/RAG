# 金融垂域 RAG 增强版

这个项目模拟银行“基金问答”场景，把 PDF 文档变成一个可检索、可生成、可评估的 RAG 系统。  
它不是只做“PDF 丢进向量库”，而是尽量还原真实金融 RAG 的关键链路：

- PDF 解析、目录层级恢复、表格保护
- chunk + metadata 入库
- Query Understanding：识别基金代码、问题类型、实时数据意图
- Query Rewrite：把口语问题扩展成金融术语
- BM25 + embedding 混合召回
- Cross-Encoder rerank，失败时规则兜底
- 动态 prompt 和合规回答约束
- mock 工具路由：净值、账户、交易状态不只靠 RAG
- Redis + 内存多级缓存
- Recall@K / MRR 评估和 badcase 输出
- badcase 导出 SFT 数据样例

## 1. 环境

默认使用你的 Anaconda `DL` 环境：

```bash
conda activate DL
pip install -r requirements.txt
```

如果不配置 Qwen API Key，服务也能跑通检索链路，只是生成阶段会返回提示文本。

## 2. 配置

复制配置文件：

```bash
copy .env.example .env
```

常用配置：

```text
QWEN_API_KEY=你的 API Key
EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
RERANK_MODEL=BAAI/bge-reranker-base
KNOWLEDGE_DIR=./knowledge_base
REDIS_URL=redis://localhost:6379/0
```

Redis 没启动也没关系，代码会自动降级到内存缓存。

## 3. 放入 PDF

把基金 PDF 放到：

```text
data/fund_docs/
```

文件名建议包含基金代码、文档类型和日期，例如：

```text
022717_永赢锐见进取混合型证券投资基金招募说明书_20241202.pdf
022717_永赢锐见进取混合型证券投资基金2026年第1季度报告_20260430.pdf
```

## 4. 检查 PDF 切分质量

这个命令只检查解析和切分，不建向量索引：

```bash
python scripts/inspect_pdfs.py
```

它会输出：

- 页数
- chunk 数
- 文档类型
- 表格 / 文本 chunk 数
- 典型关键词命中情况

## 5. 入库

```bash
python -m app.ingest --input data/fund_docs
```

入库后会生成：

```text
knowledge_base/chunks.jsonl
knowledge_base/bm25.pkl
knowledge_base/vectors.npy
```

第一次运行 embedding 和 rerank 模型会下载本地模型，速度取决于网络。

## 6. 启动服务

```bash
uvicorn app.main:app --reload --port 8000
```

## 7. 接口

### 查询理解

```bash
curl -X POST http://localhost:8000/analyze ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"022717 最新净值是多少？\"}"
```

返回会告诉你：

- 问题类型是什么
- 是否需要 RAG
- 是否需要工具
- 识别到的基金代码
- 改写后的查询

### 检索

```bash
curl -X POST http://localhost:8000/search ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"022717 赎回费是多少？\",\"fund_code\":\"022717\"}"
```

返回包含：

- query analysis
- BM25 分
- 向量分
- rerank 分
- chunk 来源、章节、页码

### SSE 流式问答

```bash
curl -N -X POST http://localhost:8000/chat/stream ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"022717 这只基金的投资范围是什么？\",\"fund_code\":\"022717\"}"
```

SSE 事件包括：

- `analysis`
- `route`
- `tool_result`
- `sources`
- `delta`
- `done`

## 8. 评估检索效果

```bash
python scripts/evaluate_retrieval.py --questions eval/questions.jsonl
```

输出指标：

- Recall@3
- Recall@5
- MRR
- badcase 数

没有命中的问题会写入：

```text
eval/badcases.jsonl
```

## 9. 导出 SFT 数据

```bash
python scripts/export_sft_data.py --badcases eval/badcases.jsonl
```

输出：

```text
sft/sft_samples.jsonl
```

这一步不训练模型，只是把 badcase 转成 LoRA/SFT 常用格式，方便说明“badcase -> 人工标注 -> SFT 数据”的闭环。

## 10. 核心流程

```text
用户问题
  -> Query Understanding
  -> Query Rewrite
  -> 路由判断：RAG / Tool / Hybrid
  -> BM25 + embedding 混合召回
  -> Cross-Encoder rerank
  -> 动态 prompt
  -> Qwen SSE 生成
  -> sources 可追溯输出
```

## 11. 小白阅读顺序

建议按这个顺序看代码：

1. `app/schemas.py`：先看系统里有哪些数据结构
2. `app/query_understanding.py`：看怎么理解用户问题
3. `app/pdf_parser.py` 和 `app/chunker.py`：看 PDF 怎么变成 chunk
4. `app/retriever.py`：看 BM25、向量、rerank 怎么组合
5. `app/prompt.py`：看不同问题怎么组织 prompt
6. `app/main.py`：看 FastAPI 接口怎么串起来
7. `scripts/evaluate_retrieval.py`：看怎么评估检索效果

