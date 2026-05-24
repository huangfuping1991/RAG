# 金融垂域 RAG 示例代码

这是一套面向“银行基金问答 / 波波之音”场景的 RAG 代码骨架，包含：

- PDF 解析与清洗
- 基于章节和表格保护的结构化切分
- metadata 入库
- BM25 + embedding 混合召回
- rerank 预留接口
- Qwen OpenAI-compatible API 生成
- FastAPI SSE 流式响应
- Redis 问答缓存

## 1. 安装依赖

```bash
conda activate DL
pip install -r requirements.txt
```

## 2. 配置环境变量

复制 `.env.example` 为 `.env`，填入 Qwen API Key。

```bash
copy .env.example .env
```

## 3. 放入基金 PDF

把基金合同、招募说明书、产品资料概要等 PDF 放到：

```text
data/fund_docs/
```

文件名建议包含基金代码和文档类型，例如：

```text
006327-基金合同-2025-01-01.pdf
006327-招募说明书-2025-01-01.pdf
```

## 4. 入库

```bash
python -m app.ingest --input data/fund_docs
```

入库后会在 `knowledge_base/` 下生成：

- `chunks.jsonl`
- `bm25.pkl`
- `vectors.npy`

## 5. 启动服务

```bash
uvicorn app.main:app --reload --port 8000
```

## 6. 请求示例

```bash
curl -N -X POST http://localhost:8000/chat/stream ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"006327 这只基金赎回费是多少？\",\"fund_code\":\"006327\"}"
```

## 核心链路

```text
PDF 文档
  -> 清洗 / 标题识别 / 表格保护
  -> chunk + metadata
  -> BM25 索引 + 向量索引
  -> metadata filter
  -> hybrid retrieval
  -> rerank
  -> prompt assembly
  -> Qwen SSE answer
```
