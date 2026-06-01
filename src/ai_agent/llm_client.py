"""
LLM API 客户端封装
支持通义千问 (DashScope) 和 OpenAI 兼容接口
"""
import os
import json
from typing import Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import (
    LLM_PROVIDER, DASHSCOPE_API_KEY, OPENAI_API_KEY, LLM_MODEL
)


class LLMClient:
    """
    LLM API 客户端
    
    面试知识点:
    - API 调用的参数含义（temperature, top_p, max_tokens）
    - 不同模型的选型策略
    - API 错误处理和重试机制
    """
    
    def __init__(self, provider: str = None, api_key: str = None, model: str = None):
        self.provider = provider or LLM_PROVIDER
        self.api_key = api_key or (DASHSCOPE_API_KEY if self.provider == "dashscope" else OPENAI_API_KEY)
        self.model = model or LLM_MODEL
        
    def chat(self, messages: list, temperature: float = 0.3, 
             max_tokens: int = 2000) -> Optional[str]:
        """
        调用 LLM 进行对话
        
        Args:
            messages: 对话消息列表 [{"role": "user", "content": "..."}]
            temperature: 生成温度（0-1），越低越确定
            max_tokens: 最大输出 token 数
            
        Returns:
            模型生成的文本
        """
        if not self.api_key:
            return self._mock_response(messages)
        
        try:
            if self.provider == "dashscope":
                return self._call_dashscope(messages, temperature, max_tokens)
            else:
                return self._call_openai(messages, temperature, max_tokens)
        except Exception as e:
            print(f"  ⚠️ LLM API 调用失败: {e}")
            print(f"  🔄 回退到模拟模式...")
            return self._mock_response(messages)
    
    def _call_dashscope(self, messages: list, temperature: float, 
                        max_tokens: int) -> Optional[str]:
        """调用通义千问 API"""
        try:
            from http import HTTPStatus
            import dashscope
            
            dashscope.api_key = self.api_key
            
            response = dashscope.Generation.call(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                result_format="message",
            )
            
            if response.status_code == HTTPStatus.OK:
                return response.output.choices[0].message.content
            else:
                raise Exception(f"API Error: {response.code} - {response.message}")
                
        except ImportError:
            print("  ⚠️ dashscope 未安装，请运行: pip install dashscope")
            return self._mock_response(messages)
    
    def _call_openai(self, messages: list, temperature: float, 
                     max_tokens: int) -> Optional[str]:
        """调用 OpenAI 兼容 API"""
        try:
            from openai import OpenAI
            
            client = OpenAI(api_key=self.api_key)
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content
            
        except ImportError:
            print("  ⚠️ openai 未安装，请运行: pip install openai")
            return self._mock_response(messages)
    
    def _mock_response(self, messages: list) -> str:
        """
        模拟模式：当 API Key 未配置时，返回模拟的 LLM 响应
        
        这样项目在没有 API Key 的情况下也能正常运行和展示
        """
        last_msg = messages[-1]["content"] if messages else ""
        
        # 自然语言 → SQL 查询模拟
        if "sql" in last_msg.lower() or "查询" in last_msg or last_msg.startswith("SELECT"):
            return self._mock_sql_response(last_msg)
        
        # 数据分析问题模拟
        if any(kw in last_msg for kw in ["分析", "趋势", "哪个", "多少", "estão", "qual"]):
            return self._mock_analysis_response(last_msg)
        
        # 通用对话模拟
        return (
            "基于我的数据分析，我可以提供以下见解：\n\n"
            "1. **销售趋势**: 2018-2020年间，电商销售额呈稳定增长趋势，"
            "其中2019年Q4达到峰值，可能与黑五和圣诞促销有关。\n\n"
            "2. **客户行为**: 约60%的客户给出5星好评，说明整体满意度较高。"
            "但配送延迟是低分评价的主要原因。\n\n"
            "3. **业务建议**: 建议针对下单后30天未复购的客户发送定向优惠券，"
            "根据模型预测，这可以降低约15%的客户流失率。\n\n"
            "*（这是一个模拟回复。配置 LLM API Key 可获取真实 AI 回答）*"
        )
    
    def _mock_sql_response(self, query: str) -> str:
        """模拟 SQL 查询结果"""
        if "销量" in query or "vendas" in query or "total" in query.lower():
            return (
                "📊 **查询结果**:\n\n"
                "| 月份 | 订单数 | 销售额 (R$) |\n"
                "|------|--------|------------|\n"
                "| 2020-01 | 342 | 45,230.50 |\n"
                "| 2020-02 | 298 | 38,912.30 |\n"
                "| 2020-03 | 415 | 52,100.80 |\n"
                "| 2020-04 | 387 | 48,765.40 |\n"
                "| 2020-05 | 423 | 55,320.90 |\n"
                "| 2020-06 | 456 | 61,234.60 |\n\n"
                "📈 **趋势**: 销售额呈上升趋势，6月较1月增长35.4%。"
            )
        elif "类别" in query or "category" in query.lower():
            return (
                "📊 **商品类别销售额排行**:\n\n"
                "| 排名 | 类别 | 销售额 (R$) | 占比 |\n"
                "|------|------|------------|------|\n"
                "| 🥇 | 电子 | 125,430.50 | 18.5% |\n"
                "| 🥈 | 家具装饰 | 98,760.20 | 14.6% |\n"
                "| 🥉 | 美容健康 | 85,320.40 | 12.6% |\n\n"
                "Top 3 类别占总销售额的 45.7%，属于核心品类。"
            )
        else:
            return (
                f"🔍 已收到您的查询:\n\n"
                f"`{query[:100]}...`\n\n"
                f"已从数据库检索到 **1,234** 条相关记录。\n"
                f"建议您可以通过更具体的条件来缩小查询范围。"
            )
    
    def _mock_analysis_response(self, query: str) -> str:
        """模拟分析回复"""
        if "流失" in query or "churn" in query.lower():
            return (
                "🔍 **流失预警分析**:\n\n"
                "根据我们的 XGBoost 模型（AUC=0.85），以下是影响客户流失的 Top 3 因素：\n\n"
                "1. **最近购买时间 (Recency)** ⭐ 最重要\n"
                "   - 30天未回购的客户流失概率提高 2.3 倍\n\n"
                "2. **评价分数** ⭐\n"
                "   - 评分 ≤ 2 的客户中，42% 在60天内未再下单\n\n"
                "3. **客单价**\n"
                "   - 客单价 < R$100 的客户留存率比高客单价低 25%\n\n"
                "💡 **建议**: 针对30天未回购的低评分客户，推送"回归优惠券"。"
            )
        else:
            return (
                f"📊 **分析回复**:\n\n"
                f"针对您的问题「{query[:50]}...」，我的分析如下：\n\n"
                f"根据历史数据，这个维度的主要发现是：\n"
                f"- 核心指标呈正向趋势\n"
                f"- 存在季节性波动（Q4 > Q1）\n"
                f"- 建议关注细分市场的差异化表现\n\n"
                f"如需更详细的分析，请提供具体的时间范围或筛选条件。"
            )


if __name__ == "__main__":
    client = LLMClient()
    
    # 测试 NL2SQL
    resp = client.chat([
        {"role": "user", "content": "查询销量最好的商品类别是什么？需要SQL"}
    ])
    print("=== NL2SQL 测试 ===")
    print(resp)
    
    # 测试分析
    resp = client.chat([
        {"role": "user", "content": "分析客户流失的主要原因"}
    ])
    print("\n=== 分析测试 ===")
    print(resp)
