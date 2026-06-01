"""
项目配置文件
"""
import os
from pathlib import Path

# ========== 路径配置 ==========
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

# ========== 数据库配置 ==========
# 默认使用 SQLite（无需安装，开箱即用）
# 如需 PostgreSQL，设置环境变量 DATABASE_URL
DB_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{PROJECT_ROOT}/database/olist.db"
)

# ========== LLM API 配置 ==========
# 优先使用通义千问（DashScope），备选 OpenAI
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "dashscope")  # dashscope | openai
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# 使用的模型名称
LLM_MODEL = os.getenv("LLM_MODEL", "qwen-turbo")  # qwen-turbo | gpt-4o-mini

# ========== 数据配置 ==========
RANDOM_SEED = 42

# ========== 数据列映射 ==========
COLUMN_MAP = {
    "customer_id": "customer_id",
    "customer_unique_id": "customer_unique_id",
    "order_id": "order_id",
    "product_id": "product_id",
    "seller_id": "seller_id",
    "order_status": "order_status",
    "order_purchase_timestamp": "order_purchase_timestamp",
    "order_approved_at": "order_approved_at",
    "order_delivered_carrier_date": "order_delivered_carrier_date",
    "order_delivered_customer_date": "order_delivered_customer_date",
    "price": "price",
    "freight_value": "freight_value",
    "payment_value": "payment_value",
    "payment_type": "payment_type",
    "review_score": "review_score",
    "product_category_name": "product_category_name",
    "seller_city": "seller_city",
    "customer_city": "customer_city",
    "customer_state": "customer_state",
}
