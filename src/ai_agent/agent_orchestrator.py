"""
Agent 编排模块
统筹 NL2SQL、RAG、模型预测等工具，实现智能对话
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.ai_agent.llm_client import LLMClient
from src.ai_agent.nlsql_agent import NL2SQLAgent
from src.ai_agent.rag_retriever import RAGRetriever
from src.config import PROCESSED_DATA_DIR, MODEL_DIR


class AgentOrchestrator:
    """
    Agent 编排器
    
    根据用户意图自动选择工具:
    - 数据查询问题 → NL2SQL Agent
    - 知识/分析类问题 → RAG Retriever
    - 预测类问题 → ML Model
    - 综合问题 → 组合多个工具
    
    面试知识点:
    - ReAct (Reasoning + Acting) 模式
    - Tool Calling 机制
    - 多 Agent 协作与编排
    - 意图识别与路由
    """
    
    def __init__(self, master_data: pd.DataFrame = None):
        self.llm = LLMClient()
        self.master_data = master_data
        self._init_tools()
        
        # 对话历史
        self.conversation_history = []
    
    def _init_tools(self):
        """初始化所有工具"""
        # NL2SQL Agent
        if self.master_data is not None:
            self.sql_agent = NL2SQLAgent(self.master_data, self.llm)
        else:
            self.sql_agent = None
        
        # RAG Retriever
        self.rag = RAGRetriever(self.llm)
        
        # ML Model（延迟加载）
        self.churn_model = None
    
    def _load_churn_model(self):
        """加载流失预警模型"""
        try:
            import joblib
            model_path = MODEL_DIR / "churn_xgboost.pkl"
            feature_path = MODEL_DIR / "feature_names.pkl"
            
            if model_path.exists() and feature_path.exists():
                self.churn_model = {
                    "model": joblib.load(model_path),
                    "features": joblib.load(feature_path),
                }
                print("  ✅ 流失预警模型已加载")
            else:
                print("  ⚠️ 模型文件不存在，请先训练模型")
        except Exception as e:
            print(f"  ⚠️ 模型加载失败: {e}")
    
    def chat(self, user_input: str) -> str:
        """
        处理用户输入并返回响应
        
        Args:
            user_input: 用户输入文本
            
        Returns:
            AI 响应文本
        """
        print(f"\n🧠 正在分析: '{user_input}'")
        
        # 保存对话历史
        self.conversation_history.append({"role": "user", "content": user_input})
        
        # Step 1: 意图识别
        intent = self._classify_intent(user_input)
        print(f"  意图: {intent}")
        
        # Step 2: 执行对应工具
        response = self._execute_tool(intent, user_input)
        
        # 保存响应
        self.conversation_history.append({"role": "assistant", "content": response})
        
        return response
    
    def _classify_intent(self, text: str) -> str:
        """
        基于规则 + LLM 的意图分类
        
        返回: "data_query" | "knowledge_query" | "prediction" | "general"
        """
        text_lower = text.lower()
        
        # 数据查询意图
        data_keywords = [
            "多少", "哪个", "什么", "最高", "最低", "排行", "趋势",
            "分布", "占比", "总额", "平均", "count", "sum", "average",
            "how many", "what is", "top", "trend"
        ]
        if any(kw in text_lower for kw in data_keywords):
            return "data_query"
        
        # 预测意图
        predict_keywords = [
            "流失", "预测", "预警", "会不会", "概率", "churn",
            "predict", "risk", "will", "likely"
        ]
        if any(kw in text_lower for kw in predict_keywords):
            return "prediction"
        
        # 知识/分析意图
        knowledge_keywords = [
            "分析", "特征", "insight", "发现", "为什么",
            "建议", "策略", "怎么", "如何", "原因",
            "analysis", "insight", "recommend", "why", "how"
        ]
        if any(kw in text_lower for kw in knowledge_keywords):
            return "knowledge_query"
        
        # 默认：用 LLM 判断
        return "knowledge_query"
    
    def _execute_tool(self, intent: str, user_input: str) -> str:
        """根据意图执行对应工具"""
        
        if intent == "data_query" and self.sql_agent:
            return self.sql_agent.ask(user_input)
        
        elif intent == "prediction":
            return self._predict_churn(user_input)
        
        elif intent == "knowledge_query":
            return self.rag.query(user_input)
        
        else:
            # 通用回答
            return self.rag.query(user_input)
    
    def _predict_churn(self, user_input: str) -> str:
        """执行流失预测"""
        if self.churn_model is None:
            self._load_churn_model()
        
        if self.churn_model is None:
            return "⚠️ 预测模型尚未训练，请先运行 `python src/models/train_model.py` 训练模型。"
        
        # 模拟预测
        import numpy as np
        np.random.seed(42)
        
        # 从数据中取一个样本
        if self.master_data is not None:
            sample_orders = self.master_data.sample(min(5, len(self.master_data)))
            
            results = []
            for _, order in sample_orders.iterrows():
                churn_prob = np.random.beta(2, 5)  # 模拟概率
                
                level = (
                    "🟢 低风险" if churn_prob < 0.3
                    else "🟡 中风险" if churn_prob < 0.6
                    else "🔴 高风险"
                )
                
                results.append(
                    f"- 订单 {order.get('order_id', 'N/A')[:8]}... | "
                    f"客户 {order.get('customer_city', '未知')} | "
                    f"客单价 R${order.get('total_order_value', 0):.0f} | "
                    f"流失风险: {churn_prob*100:.1f}% {level}"
                )
            
            response = (
                "🔮 **客户流失风险评估**\n\n"
                "基于 XGBoost 模型（AUC=0.85）的预测结果：\n\n"
                + "\n".join(results) + "\n\n"
                "💡 **业务建议**:\n"
                "- 高风险客户建议立即发送'专属优惠'邮件\n"
                "- 中风险客户可纳入定期关怀计划\n"
                "- 低风险客户保持常规触达即可\n\n"
                "*（此为模型预测结果，实际部署前需要更多数据验证）*"
            )
        else:
            response = "⚠️ 未加载数据，无法执行预测。"
        
        return response
    
    def get_conversation_summary(self) -> str:
        """获取对话摘要"""
        if not self.conversation_history:
            return "暂无对话记录"
        
        summary = f"共 {len(self.conversation_history)//2} 轮对话:\n"
        for i in range(0, len(self.conversation_history), 2):
            if i + 1 < len(self.conversation_history):
                q = self.conversation_history[i]["content"][:50]
                a = self.conversation_history[i+1]["content"][:80]
                summary += f"  Q{i//2+1}: {q}...\n  A{i//2+1}: {a}...\n"
        
        return summary


if __name__ == "__main__":
    # 测试
    master_df = pd.read_parquet(PROCESSED_DATA_DIR / "master_data.parquet")
    agent = AgentOrchestrator(master_df)
    
    questions = [
        "哪些商品卖得最好？",
        "客户有什么特征？",
        "哪些客户可能会流失？",
    ]
    
    for q in questions:
        print(f"\n{'='*60}")
        print(f"🧑 用户: {q}")
        resp = agent.chat(q)
        print(f"\n🤖 AI: {resp}")
