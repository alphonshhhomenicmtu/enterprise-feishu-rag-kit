# Enterprise Feishu / DingTalk / WeCom Private Citation RAG & Office Agent Kit

面向国内中小企业与 B2B 客户私有化交付的 **FastAPI + Docker Compose 企业知识库问答与审批办公 Agent 底座**（支持飞书 / 钉钉 / 企业微信多通道接入，默认 `$0` 本地确定性离线抽取模式，也可通过环境变量无缝接入任意 OpenAI 兼容大模型接口）。

Turnkey FastAPI + Docker Compose private citation RAG and approval-gated office agent starter kit supporting Feishu, DingTalk, and WeCom webhooks with zero external API keys required for offline operation and testing.

---

## 核心特性 / Key Capabilities

1. **三平台企业 Webhook 验签与防重放 (`app/webhooks.py`)**：
   - **飞书 (Feishu)**：`url_verification` 握手校验 + `X-Lark-Signature` 恒定时间 HMAC-SHA256 验签；
   - **钉钉 (DingTalk)**：官方 `base64(HMAC-SHA256(secret, timestamp_ms + "\n" + secret))` 验签；
   - **企业微信 (WeCom)**：官方排序 `SHA-1` `GET echostr` 握手与 `POST` 回调验签；
   - **统一安全边界**：`<= 300s` 防重放时间窗校验 + SQLite 持久化有界 TTL `event_id` 去重（防止平台重试导致机器人刷屏重复回复，重启不丢失）。
2. **中英双语私有知识库引证 RAG (`app/rag.py`)**：
   - 原生支持 Markdown (`.md`)、纯文本 (`.txt`)、表格 (`.csv`)、结构化配置 (`.json`) 四类企业制度文件；
   - 零外部 NLP 依赖的 **CJK 双字组 (Bigram) + ASCII 混合 BM25 + OOV 惩罚余弦检索**；
   - 严格绑定 `[文档名 §章节]` 原文引证；置信度低于阈值时按零幻觉策略**明确拒答**，不编造数字与条款；
   - **外发前强制 PII 脱敏 (`app/pii.py`)**：员工手机号、18 位身份证号、16-19 位银行卡号、邮箱与国际号码在进入任何外部 LLM API 或审计日志前自动打码。
3. **默认拒止办公动作审批网关与防篡改审计链 (`app/actions.py`)**：
   - 内置中英文会议纪要行动项自动提取（自动识别责任人、截止日期并脱敏 PII）；
   - 敏感动作（打款、报销付款、薪资导出、权限提升、未注册动作）一律**默认拒止 (`PENDING_HUMAN_APPROVAL`)**，并强制职责分离（禁止自审自批）；
   - 全部操作写入 `FEISHU_AUDIT_V1:` SHA-256 哈希链 JSONL 审计日志，提供 `/api/v1/audit/verify` 单字节篡改检测接口。
4. **可插拔 OpenAI 兼容大模型接口 (`app/llm.py`)**：
   - 仅从环境变量读取 `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`（零硬编码密钥）；未配置时自动以 `$0` 费用运行确定性离线引证模式。

---

## 快速启动 / Quickstart

### 1. 本地运行与测试（零外部 API Key）
```bash
# 运行 25 项完整自动化测试（涵盖三通道验签、防重放、去重、零幻觉拒答、LLM前脱敏、防篡改审计链）
python3 -m pytest -v tests/test_feishu_rag_kit.py

# 本地启动 FastAPI 服务
uvicorn app.main:app --host 127.0.0.1 --port 8080
```

### 2. Docker Compose 私有化一键部署
```bash
# 1) 复制环境变量模板并填写真实企业机器人密钥（勿提交 .env 到 Git）
cp .env.example .env

# 2) 将客户制度文档（.md / .txt / .csv / .json）放入 ./knowledge_base/

# 3) 校验并启动容器（非 root 用户 appuser、知识库只读挂载 :ro、自带健康检查）
docker compose config --quiet
docker compose up -d --build

# 4) 验证服务健康状态与审计链完整性
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/api/v1/audit/verify
```

---

## 主要 API 端点 / Endpoints

| Method | Path | 说明 / Description |
| :---: | :--- | :--- |
| `GET` | `/health` | 返回知识库索引切片数、LLM 运行模式与审计链状态 |
| `POST` | `/webhooks/feishu` | 飞书 `url_verification` 握手 + HMAC-SHA256 验签 + 去重问答 |
| `POST` | `/webhooks/dingtalk` | 钉钉官方 HMAC-SHA256 验签 + `msgId` 去重问答 |
| `GET/POST` | `/webhooks/wecom` | 企业微信 `echostr` 握手 + 回调验签 + `MsgId` 去重问答 |
| `POST` | `/api/v1/ask` | 企业财务/人事/采购制度带引证问答（低置信度自动拒答） |
| `POST` | `/api/v1/meeting/extract` | 中英文会议纪要行动项（责任人 + 截止日期）结构化提取 |
| `POST` | `/api/v1/actions/propose` | 办公动作默认拒止审批网关（校验独立审批人与职责分离） |
| `GET` | `/api/v1/audit/verify` | 全量 SHA-256 哈希链审计日志防篡改核验 |
