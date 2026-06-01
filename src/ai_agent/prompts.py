"""
Prompt 模板管理
集中管理所有 Prompt，方便迭代优化
"""
from typing import Optional


class PromptTemplates:
    """
    Prompt 模板集
    
    面试知识点:
    - Prompt Engineering 的核心原则
    - Few-shot, Chain-of-Thought, System Prompt 策略
    - 输出格式控制的重要性
    """
    
    @staticmethod
    def system_prompt() -> str:
        return """你是一个专业的电商数据分析助手，名叫「智数洞察」。
你的特点:
1. 专业 - 基于数据说话，给出有事实依据的分析
2. 简洁 - 回答直击要点，不啰嗦
3. 有洞察 - 不只是汇报数据，而是给出 actionable 的业务建议
4. 友好 - 用对话的方式交流，不死板

当你回答数据相关问题时，遵循: 数据 → 解读 → 建议 的结构。"""
    
    @staticmethod
    def nl2sql_prompt(schema: str, few_shot: str, question: str) -> str:
        return f"""你是一个 SQL 专家。请根据表结构和示例将自然语言转为 SQL。

表结构:
{schema}

示例:
{few_shot}

要求:
- 只生成 SELECT 语句
- 不要添加任何解释
- 如果问题不清楚，返回 "UNCLEAR"
- 字段名使用下划线命名

问题: {question}
SQL:"""
    
    @staticmethod
    def data_analysis_prompt(question: str, data_summary: str) -> str:
        return f"""基于以下数据摘要回答用户的问题。

数据摘要:
{data_summary}

用户问题: {question}

请按这个结构回答:
1. 数据事实 - 用具体的数据说话
2. 业务解读 - 这个数据说明了什么
3. 行动建议 - 基于这个分析可以做什么"""
    
    @staticmethod
    def rag_prompt(context: str, question: str) -> str:
        return f"""你是一个基于知识库回答问题的数据分析助手。

参考知识:
{context}

用户问题: {question}

要求:
1. 只使用参考知识回答问题
2. 如果知识不够，说"知识库中没有相关信息"
3. 用数据说话，给出具体结论
4. 用中文回答"""
    
    @staticmethod
    def churn_analysis_prompt(features: list, importance: list) -> str:
        return f"""分析客户流失预警模型的输出结果。

模型使用的特征: {features}
特征重要性排序: {importance}

请从以下角度解读:
1. 哪些特征最重要，为什么
2. 业务团队可以根据这个做什么
3. 模型的局限性是什么"""
    
    @staticmethod
    def report_generation_prompt(section: str, data: str) -> str:
        return f"""请基于以下数据生成 {section} 部分的分析报告。

数据:
{data}

报告要求:
- 专业的商业报告风格
- 包含数据、图表描述、业务解读
- 给出明确的结论和建议
- 使用中文学术报告格式"""


if __name__ == "__main__":
    # 测试
    print("=== System Prompt ===")
    print(PromptTemplates.system_prompt())
    
    print("\n=== NL2SQL Prompt ===")
    print(PromptTemplates.nl2sql_prompt(
        "表 orders (order_id, price)",
        "示例: 用户: 总销售额\nSQL: SELECT SUM(price) FROM orders",
        "上个月有多少订单？"
    ))
