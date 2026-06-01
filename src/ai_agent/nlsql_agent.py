"""
自然语言 → SQL Agent 模块
让用户用自然语言查询数据库
"""
import re
from typing import Optional, Tuple
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.ai_agent.llm_client import LLMClient


# SQL 表结构描述（喂给 LLM 的 Schema Context）
TABLE_SCHEMA = """
数据库表: orders（电商订单主表）
字段说明:
  - order_id: 订单ID (文本)
  - customer_id: 客户ID (文本)
  - customer_city: 客户城市 (文本)
  - customer_state: 客户所在州 (文本) 例如: SP, RJ, MG
  - order_status: 订单状态 (文本) delivered=已送达, canceled=已取消, shipped=已发货
  - total_order_value: 订单总金额 (数值, 包含运费)
  - total_items: 商品件数 (整数)
  - total_price: 商品总价 (数值)
  - total_freight: 运费 (数值)
  - delivery_time_days: 配送天数 (数值)
  - is_late_delivery: 是否延迟配送 (0=准时, 1=延迟)
  - review_score: 客户评分 (1-5)
  - main_category: 主要商品类别 (文本)
  - main_payment_type: 支付方式 (文本) credit_card, boleto, voucher
  - purchase_month: 购买月份 (1-12)
  - purchase_year: 购买年份 (2018-2020)
  - is_weekend: 是否周末购买 (0=工作日, 1=周末)
"""


class NL2SQLAgent:
    """
    自然语言 → SQL 查询 Agent
    
    架构设计:
    User Query → LLM (生成SQL) → 执行SQL → 格式化结果 → 返回用户
    
    面试知识点:
    - NL2SQL 的架构设计
    - Prompt Engineering 的 few-shot 技巧
    - SQL 安全防护（只允许 SELECT）
    - 结果校验与幻觉处理
    """
    
    # Few-shot 示例
    FEW_SHOT_EXAMPLES = """
    示例1:
    用户: 上个月卖了多少单？
    SQL: SELECT COUNT(*) as order_count FROM orders WHERE purchase_month = 6 AND purchase_year = 2020;
    
    示例2:
    用户: 哪个州的销售额最高？
    SQL: SELECT customer_state, SUM(total_order_value) as total_sales 
         FROM orders GROUP BY customer_state ORDER BY total_sales DESC LIMIT 5;
    
    示例3:
    用户: 评分最高的商品类别是什么？
    SQL: SELECT main_category, AVG(review_score) as avg_score 
         FROM orders WHERE review_score IS NOT NULL 
         GROUP BY main_category ORDER BY avg_score DESC LIMIT 5;
    
    示例4:
    用户: 延迟配送的订单有多少？
    SQL: SELECT is_late_delivery, COUNT(*) as cnt 
         FROM orders GROUP BY is_late_delivery;
    
    示例5:
    用户: 各类支付方式的使用占比？
    SQL: SELECT main_payment_type, COUNT(*) as cnt 
         FROM orders GROUP BY main_payment_type 
         ORDER BY cnt DESC;
    """
    
    def __init__(self, data: pd.DataFrame, llm_client: LLMClient = None):
        self.data = data
        self.llm = llm_client or LLMClient()
        
        # 安全规则：只允许 SELECT 查询
        self._unsafe_keywords = [
            "DROP", "DELETE", "INSERT", "UPDATE", "ALTER", "CREATE",
            "TRUNCATE", "EXEC", "EXECUTE", "--", "/*", "*/"
        ]
    
    def ask(self, question: str) -> str:
        """
        用自然语言问数据问题
        
        Args:
            question: 用户的问题，如"上个月销量最好的商品是什么？"
            
        Returns:
            格式化的回答（包含数据和解释）
        """
        print(f"\n🤔 用户提问: {question}")
        
        # Step 1: LLM 生成 SQL
        sql = self._generate_sql(question)
        if not sql:
            return "❌ 无法理解您的问题，请换个方式提问。"
        
        print(f"  📝 生成的 SQL: {sql}")
        
        # Step 2: SQL 安全校验
        is_safe, error_msg = self._validate_sql(sql)
        if not is_safe:
            return f"⛔ {error_msg}"
        
        # Step 3: 执行 SQL
        success, result = self._execute_sql(sql)
        if not success:
            return f"❌ 查询执行出错: {result}"
        
        # Step 4: 格式化结果
        response = self._format_result(question, sql, result)
        
        return response
    
    def _generate_sql(self, question: str) -> Optional[str]:
        """使用 LLM 将自然语言转换为 SQL"""
        
        prompt = f"""你是一个 SQL 专家。请根据用户的问题和数据库表结构，生成对应的 SQL 查询语句。

{ TABLE_SCHEMA }

{FEW_SHOT_EXAMPLES}

注意事项:
1. 只生成 SELECT 语句
2. 表名使用 "orders"
3. 不要添加任何解释，只返回 SQL 代码
4. 如果问题不清楚，返回 "UNCLEAR"

现在请为以下问题生成 SQL:
用户: {question}
SQL:"""
        
        response = self.llm.chat([
            {"role": "system", "content": "你是一个 SQL 专家，只输出 SQL 语句。"},
            {"role": "user", "content": prompt}
        ], temperature=0.1)
        
        # 提取 SQL
        sql = self._extract_sql(response)
        return sql
    
    def _extract_sql(self, text: str) -> Optional[str]:
        """从 LLM 回复中提取 SQL 语句"""
        if not text:
            return None
        
        # 尝试从代码块中提取
        code_blocks = re.findall(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL)
        if code_blocks:
            sql = code_blocks[0].strip()
            if sql.upper().startswith("SELECT"):
                return sql
        
        # 直接提取 SELECT 语句
        lines = text.strip().split("\n")
        for line in lines:
            line = line.strip()
            if line.upper().startswith("SELECT"):
                return line
        
        # 如果 LLM 没有返回有效的 SQL，使用规则匹配
        return self._rule_based_sql(text)
    
    def _rule_based_sql(self, text: str) -> Optional[str]:
        """基于规则的 SQL 生成（fallback）"""
        text_lower = text.lower()
        
        if "销量" in text_lower or "vendas" in text_lower or "销售额" in text_lower:
            return "SELECT main_category, SUM(price) as total_sales FROM orders GROUP BY main_category ORDER BY total_sales DESC LIMIT 5"
        
        if "评价" in text_lower or "评分" in text_lower or "review" in text_lower:
            return "SELECT main_category, AVG(review_score) as avg_score, COUNT(*) as cnt FROM orders WHERE review_score IS NOT NULL GROUP BY main_category ORDER BY avg_score DESC LIMIT 5"
        
        if "州" in text_lower or "state" in text_lower or "地域" in text_lower:
            return "SELECT customer_state, COUNT(*) as order_count, SUM(price) as total_sales FROM orders GROUP BY customer_state ORDER BY total_sales DESC LIMIT 5"
        
        if "延迟" in text_lower or "late" in text_lower or "配送" in text_lower:
            return "SELECT is_late_delivery, COUNT(*) as cnt FROM orders GROUP BY is_late_delivery"
        
        if "支付" in text_lower or "payment" in text_lower:
            return "SELECT payment_type, COUNT(*) as cnt FROM orders GROUP BY payment_type ORDER BY cnt DESC"
        
        if "月" in text_lower or "month" in text_lower or "趋势" in text_lower:
            return "SELECT purchase_year, purchase_month, COUNT(*) as order_count, SUM(price) as total_sales FROM orders GROUP BY purchase_year, purchase_month ORDER BY purchase_year, purchase_month"
        
        if "总数" in text_lower or "count" in text_lower or "多少" in text_lower:
            return "SELECT COUNT(*) as total_orders, SUM(price) as total_sales, AVG(price) as avg_order_value FROM orders"
        
        return None
    
    def _validate_sql(self, sql: str) -> Tuple[bool, str]:
        """SQL 安全校验"""
        sql_upper = sql.upper()
        
        # 只允许 SELECT
        if not sql_upper.strip().startswith("SELECT"):
            return False, "只允许执行 SELECT 查询。"
        
        # 检查危险关键词
        for kw in self._unsafe_keywords:
            if kw in sql_upper:
                return False, f"查询包含不安全的关键词: {kw}"
        
        return True, ""
    
    def _execute_sql(self, sql: str) -> Tuple[bool, any]:
        """执行 SQL 查询（在 Pandas DataFrame 上模拟 SQL）"""
        try:
            # 简化：使用 pandasql 或手动解析
            # 这里我们用 pandas 的 query 功能做简化实现
            # 实际项目可以用 pandasql 库或直接连接数据库
            
            result = self._pandas_query(sql)
            return True, result
            
        except Exception as e:
            return False, str(e)
    
    def _pandas_query(self, sql: str) -> pd.DataFrame:
        """
        在 Pandas 上模拟执行 SQL 查询
        这是一个简化实现，实际项目中应使用数据库或 pandasql
        """
        sql_lower = sql.lower()
        df = self.data.copy()
        
        # 处理 SELECT 字段
        select_match = re.search(r"select\s+(.*?)\s+from", sql_lower, re.IGNORECASE)
        if not select_match:
            return pd.DataFrame({"error": ["无法解析SQL"]})
        
        select_part = select_match.group(1).strip()
        
        # 处理 WHERE 条件
        where_match = re.search(r"where\s+(.*?)(?:group by|order by|limit|$)", sql_lower, re.IGNORECASE)
        if where_match:
            where_clause = where_match.group(1).strip()
            # 简单处理常见条件
            for col in df.columns:
                if f"{col.lower()} is not null" in where_clause:
                    df = df[df[col].notna()]
                elif f"{col.lower()} is null" in where_clause:
                    df = df[df[col].isna()]
        
        # 处理 GROUP BY
        group_match = re.search(r"group by\s+(.*?)(?:order by|limit|$)", sql_lower, re.IGNORECASE)
        group_cols = []
        if group_match:
            group_str = group_match.group(1).strip()
            for col in [c.strip() for c in group_str.split(",")]:
                if col in df.columns:
                    group_cols.append(col)
        
        # 处理聚合
        agg_funcs = {}
        for func in ["sum", "avg", "count", "max", "min"]:
            pattern = rf"{func}\((.*?)\)"
            matches = re.findall(pattern, sql_lower)
            for match in matches:
                col_name = match.strip().replace("`", "")
                if col_name == "*" or col_name == "1":
                    col_name = "order_id"
                if func == "count":
                    agg_funcs["count"] = ("order_id", "count")
                elif col_name in df.columns:
                    if func == "sum":
                        agg_funcs["sum"] = (col_name, "sum")
                    elif func == "avg":
                        agg_funcs["avg"] = (col_name, "mean")
        
        if group_cols and agg_funcs:
            agg_dict = {v[0]: v[1] for v in agg_funcs.values()}
            result = df.groupby(group_cols).agg(**agg_dict).reset_index()
        else:
            result = df
        
        # 处理 ORDER BY
        order_match = re.search(r"order by\s+(.*?)(?:limit|$)", sql_lower, re.IGNORECASE)
        if order_match:
            order_str = order_match.group(1).strip()
            parts = order_str.split(",")
            order_cols = []
            ascending = []
            for part in parts:
                part = part.strip()
                col = part.split()[0] if " " in part else part
                is_desc = "desc" in part.lower()
                if col in result.columns:
                    order_cols.append(col)
                    ascending.append(not is_desc)
            if order_cols:
                result = result.sort_values(by=order_cols, ascending=ascending)
        
        # 处理 LIMIT
        limit_match = re.search(r"limit\s+(\d+)", sql_lower, re.IGNORECASE)
        if limit_match:
            limit = int(limit_match.group(1))
            result = result.head(limit)
        
        return result
    
    def _format_result(self, question: str, sql: str, result: pd.DataFrame) -> str:
        """格式化查询结果为可读的回答"""
        if result.empty or len(result) == 0:
            return "📭 查询结果为空，没有找到匹配的数据。"
        
        # 限制显示行数
        display_df = result.head(10)
        
        # 构建回复
        response_parts = [f"📊 **查询结果**\n"]
        response_parts.append(f"> 问题: _{question}_\n")
        response_parts.append(f"```sql\n{sql}\n```\n")
        
        # 表格展示
        response_parts.append(display_df.to_markdown(index=False))
        
        if len(result) > 10:
            response_parts.append(f"\n*...共 {len(result)} 条记录，仅显示前 10 条*")
        
        return "\n".join(response_parts)


if __name__ == "__main__":
    from src.config import PROCESSED_DATA_DIR
    
    # 加载数据
    master_df = pd.read_parquet(PROCESSED_DATA_DIR / "master_data.parquet")
    
    agent = NL2SQLAgent(master_df)
    
    # 测试几个问题
    questions = [
        "哪个州的销售额最高？",
        "评价最好的商品类别是什么？",
        "延迟配送的订单有多少？",
        "各月的销售趋势如何？",
    ]
    
    for q in questions:
        print(f"\n{'='*60}")
        resp = agent.ask(q)
        print(resp)
