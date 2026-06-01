# 📊 智数洞察 · AI智能数据分析平台

> 一个端到端的电商数据分析平台，融合 **ETL数据处理 → EDA分析 → ML建模 → LLM Agent → Web部署** 全流程。

---

## 🚀 快速启动

### 前置条件

- Python 3.10+
- pip / conda

### 安装与运行

```bash
# 1. 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 2. 安装依赖
pip install -r requirements.txt

# 3. 生成模拟数据
python src/data_generator.py

# 4. 运行 ETL 流程
python src/etl/pipeline.py

# 5. 训练 ML 模型（可选）
python src/models/train_model.py

# 6. 启动 Web 应用
streamlit run app/app.py
```

浏览器访问 `http://localhost:8501`

---

## 🎯 项目模块

### 1️⃣ 数据生成 (`src/data_generator.py`)
生成模拟的 Olist 电商数据（8张关联表，1万+订单）

### 2️⃣ ETL 清洗 (`src/etl/`)
- 缺失值处理、异常值检测、类型转换
- 特征工程（RFM模型、时间特征、客户行为特征）
- 多表合并为主分析表

### 3️⃣ 数据分析与可视化 (`src/visualization/`)
- Matplotlib/Seaborn/Plotly 专业图表
- 销售趋势、评分分布、品类分析、地域分析、配送分析、RFM分群

### 4️⃣ 机器学习 (`src/models/`)
- XGBoost 客户流失预警模型
- SHAP 模型解释
- 交叉验证 + 性能评估

### 5️⃣ AI Agent (`src/ai_agent/`)
- **NL2SQL**: 自然语言 → SQL 查询
- **RAG**: 基于知识库的检索增强问答
- **Agent Orchestrator**: 智能意图识别与工具编排

### 6️⃣ Web 应用 (`app/app.py`)
- Streamlit 交互式仪表盘
- 4 个页面：概览、分析、ML模型、AI对话

---

## 📁 项目结构

```
ai-data-platform/
├── src/
│   ├── config.py                # 全局配置
│   ├── data_generator.py        # 模拟数据生成
│   ├── etl/
│   │   ├── clean_data.py        # 数据清洗
│   │   ├── feature_engineering.py # 特征工程
│   │   └── pipeline.py          # ETL 流水线
│   ├── visualization/
│   │   └── charts.py            # 可视化图表
│   ├── models/
│   │   ├── build_features.py    # 训练数据构建
│   │   ├── train_model.py       # 模型训练
│   │   └── evaluate_model.py    # 模型评估+SHAP
│   └── ai_agent/
│       ├── llm_client.py        # LLM API 客户端
│       ├── nlsql_agent.py       # NL2SQL Agent
│       ├── rag_retriever.py     # RAG 检索器
│       ├── agent_orchestrator.py # Agent 编排
│       └── prompts.py           # Prompt 模板
├── app/
│   └── app.py                   # Streamlit 应用
├── data/                        # 数据存储
├── models/                      # 模型存储
├── database/
│   └── schema.sql               # 数据库 Schema
├── reports/                     # 分析报告
├── Dockerfile                   # 容器化
└── docker-compose.yml
```

---

## 🧠 面试准备要点

### 这个项目能展示的能力

| 能力 | 在项目中的体现 |
|------|--------------|
| **Python编程** | 全项目 Python，模块化设计、异常处理 |
| **SQL** | 数据库 schema 设计、窗口函数、索引优化 |
| **数据清洗** | 缺失值处理策略、异常值检测、ETL 流程设计 |
| **可视化** | 多维度 EDA、业务导向的图表设计 |
| **机器学习** | XGBoost、交叉验证、AUC/F1、过拟合处理 |
| **模型解释** | SHAP 特征重要性、依赖图 |
| **LLM应用** | NL2SQL、RAG、Agent 编排、Prompt Engineering |
| **工程化** | Streamlit、Docker、Git、模块化架构 |

### 面试回答框架 (STAR)

参考文档 `实习冲刺计划-AI智能数据分析平台.md` 中的详细面试题回答。

---

## 🔧 自定义配置

在 `src/config.py` 或 `.env` 文件中配置：

```bash
# LLM API (可选，无 API Key 时使用模拟模式)
DASHSCOPE_API_KEY=sk-your-key
OPENAI_API_KEY=sk-your-key

# 数据库
DATABASE_URL=sqlite:///database/olist.db
```

---

## 📝 许可证

仅供学习交流使用。
