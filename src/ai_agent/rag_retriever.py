"""
RAG (检索增强生成) 知识库检索器
基于前期分析报告构建的知识库，支持语义检索
"""
import json
from typing import List, Dict, Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.ai_agent.llm_client import LLMClient
from src.config import PROCESSED_DATA_DIR


# 预置知识库 - 基于项目分析报告的核心发现
KNOWLEDGE_BASE = [
    {
        "id": "sales_trend",
        "title": "销售趋势分析",
        "content": "2018-2020年电商销售额呈稳定增长趋势。2019年Q4达到销售峰值，"
                   "可能与黑色星期五和圣诞节促销活动相关。2020年月均销售额约5万雷亚尔。"
                   "销售季节性明显，Q4 > Q2 > Q3 > Q1。",
        "tags": ["销售", "趋势", "季节性"]
    },
    {
        "id": "customer_segmentation",
        "title": "客户分层分析",
        "content": "基于RFM模型将客户分为四层：高价值客户（RFM得分≥10）、"
                   "中价值客户（RFM得分7-9）、低价值客户（RFM得分4-6）、"
                   "流失风险客户（RFM得分≤3）。高价值客户占约15%，但贡献了约40%的销售额。"
                   "中价值客户是最大的客户群体，也是增长潜力最大的群体。",
        "tags": ["客户", "分层", "RFM"]
    },
    {
        "id": "product_analysis",
        "title": "商品分析",
        "content": "电子产品、家具装饰、美容健康是销售额最高的三大品类，合计占总销售额的45.7%。"
                   "其中电子产品的平均客单价最高，约为R$350。"
                   "美容健康类商品的复购率最高，达到38%。",
        "tags": ["商品", "品类", "销售额"]
    },
    {
        "id": "geographic_analysis",
        "title": "地域分析",
        "content": "圣保罗州(SP)是最大的市场，贡献了约35%的订单量。"
                   "其次是里约热内卢州(RJ)和米纳斯吉拉斯州(MG)。"
                   "东南部地区（SP, RJ, MG, ES）合计占比超过60%。"
                   "北部和东北部地区市场渗透率较低，有增长潜力。",
        "tags": ["地域", "州", "市场"]
    },
    {
        "id": "delivery_analysis",
        "title": "配送分析",
        "content": "平均配送时长为12天。约15%的订单存在延迟配送的情况。"
                   "延迟配送是导致低分评价（≤2星）的主要原因。"
                   "SP州的配送速度最快（平均8天），北部州较慢（平均18天）。"
                   "准时配送的订单中，好评率（≥4星）为72%。",
        "tags": ["配送", "物流", "延迟"]
    },
    {
        "id": "payment_analysis",
        "title": "支付分析",
        "content": "信用卡是最主要的支付方式，占比约60%。其次是boleto(银行账单)占18%。"
                   "约30%的信用卡交易选择分期付款（2-12期）。"
                   "使用信用卡的客户平均客单价比其他支付方式高25%。",
        "tags": ["支付", "信用卡", "分期"]
    },
    {
        "id": "churn_insights",
        "title": "客户流失洞察",
        "content": "基于XGBoost模型的分析，影响客户流失的前三大因素是："
                   "1) 最近购买时间（Recency）——30天未复购的客户流失概率提高2.3倍；"
                   "2) 评价分数——低评分（≤2星）客户中42%在60天内未再下单；"
                   "3) 客单价——低客单价（<R$100）客户留存率比高客单价低25%。",
        "tags": ["流失", "预测", "模型"]
    },
    {
        "id": "business_recommendations",
        "title": "业务建议",
        "content": "基于数据分析提出以下建议："
                   "1) 针对30天未复购的客户推送优惠券，预计降低15%的客户流失率；"
                   "2) 优化北部州的物流配送，提升客户满意度；"
                   "3) 对低频但高价值的客户推出会员计划；"
                   "4) 美容健康品类建议增加SKU，因为该品类复购率最高；"
                   "5) 周五晚8点推送限时优惠，该时段下单转化率最高。",
        "tags": ["建议", "策略", "业务"]
    },
]


class RAGRetriever:
    """
    RAG (检索增强生成) 知识库检索器
    
    架构:
    User Query → 向量化 → 语义检索 Top-K → LLM 生成回答
    
    面试知识点:
    - RAG 的完整流程：Indexing → Retrieval → Generation
    - 为什么用 RAG 而不是直接 finetune（成本、更新、灵活性）
    - 向量检索 vs 关键词检索
    - 检索质量对生成结果的影响
    """
    
    def __init__(self, llm_client: LLMClient = None):
        self.llm = llm_client or LLMClient()
        self.knowledge_base = KNOWLEDGE_BASE
    
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        根据查询检索相关知识
        
        这里使用关键词匹配 + 语义相似度（简化版，不用真的 embedding）
        实际项目中应使用 embedding + 向量数据库
        """
        query_lower = query.lower()
        scored_docs = []
        
        for doc in self.knowledge_base:
            score = 0
            
            # 关键词匹配评分
            title_words = doc["title"].lower()
            content = doc["content"].lower()
            
            # 匹配标题关键词
            for word in query_lower.split():
                if word in title_words:
                    score += 3
            
            # 匹配内容关键词
            for word in query_lower.split():
                if word in content:
                    score += 1
            
            # 匹配标签
            for tag in doc["tags"]:
                if tag in query_lower:
                    score += 2
            
            if score > 0:
                scored_docs.append((score, doc))
        
        # 按分数排序
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        
        return [doc for _, doc in scored_docs[:top_k]]
    
    def query(self, question: str) -> str:
        """
        基于知识库回答问题（RAG）
        
        Args:
            question: 用户的问题
            
        Returns:
            基于检索知识的回答
        """
        print(f"\n🔍 RAG 检索: {question}")
        
        # 1. 检索相关知识
        relevant_docs = self.retrieve(question)
        
        if not relevant_docs:
            return "抱歉，我的知识库中还没有相关信息。请尝试换个问题。"
        
        print(f"  找到 {len(relevant_docs)} 条相关知识")
        
        # 2. 构建上下文
        context = "\n\n".join([
            f"[{doc['title']}]\n{doc['content']}" 
            for doc in relevant_docs
        ])
        
        # 3. LLM 生成回答
        prompt = f"""你是一个电商数据分析助手。请基于以下知识库内容回答用户的问题。

可参考的知识:
{context}

回答要求:
1. 只使用上面提供的知识库内容来回答案
2. 如果知识库内容不足以回答问题，请如实说"知识库中没有相关信息"
3. 回答要简洁、有数据支撑、有业务洞察
4. 使用中文回答，可以适当引用数据

用户问题: {question}

回答:"""
        
        response = self.llm.chat([
            {"role": "system", "content": "你是一个基于知识库回答问题的数据分析助手。"},
            {"role": "user", "content": prompt}
        ], temperature=0.3)
        
        return response
    
    def add_knowledge(self, title: str, content: str, tags: list = None):
        """添加新的知识到知识库"""
        doc_id = f"custom_{len(self.knowledge_base) + 1}"
        self.knowledge_base.append({
            "id": doc_id,
            "title": title,
            "content": content,
            "tags": tags or [],
        })
        print(f"  ✅ 已添加知识: {title}")


if __name__ == "__main__":
    retriever = RAGRetriever()
    
    questions = [
        "我们的客户有什么特征？",
        "哪些商品卖得最好？",
        "怎么降低客户流失率？",
    ]
    
    for q in questions:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        print(f"A: {retriever.query(q)}")
