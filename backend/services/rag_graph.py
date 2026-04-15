"""
基于LangGraph的RAG流程
实现查找、分析、归纳、总结功能
"""
import datetime
from typing import TypedDict, List, Dict, Annotated
from langgraph.graph import StateGraph, END
import operator
from models.llm_model import get_llm
from services.vector_store import get_vector_store
import config
import re



class RAGState(TypedDict):
    """RAG状态定义"""
    question: str  # 用户问题
    session_id: str
    history_summary: str
    recent_history: List[Dict]
    question_type: str  # 问题类型: search/analyze/summarize/conclude
    retrieved_docs: List[Dict]  # 检索到的文档
    filtered_docs: List[Dict]  # 过滤后的文档
    reasoning_steps: Annotated[List[str], operator.add]  # 推理步骤
    answer: str  # 最终答案
    sources: List[str]  # 引用来源


class RAGGraph:
    """RAG图工作流"""
    
    def __init__(self):
        """初始化RAG图"""
        self.llm = get_llm()
        # self.vector_store = get_vector_store()
        self.graph = self._build_graph()
        self.session_memory = {}
        self.max_recent_turns = 3
    
    def _build_graph(self) -> StateGraph:
        """构建LangGraph工作流"""
        # 创建图
        workflow = StateGraph(RAGState)
        
        # 添加节点
        workflow.add_node("load_memory", self.load_memory)
        workflow.add_node("classify_question", self.classify_question)
        workflow.add_node("retrieve_documents", self.retrieve_documents)
        workflow.add_node("filter_documents", self.filter_documents)
        workflow.add_node("generate_answer", self.generate_answer)
        workflow.add_node("refine_answer", self.refine_answer)
        
        # 设置入口
        workflow.set_entry_point("load_memory")
        
        # 添加边
        workflow.add_edge("load_memory", "classify_question")
        workflow.add_edge("classify_question", "retrieve_documents")
        workflow.add_edge("retrieve_documents", "filter_documents")
        workflow.add_edge("filter_documents", "generate_answer")
        workflow.add_edge("generate_answer", "refine_answer")
        workflow.add_edge("refine_answer", END)
        
        # 编译图
        return workflow.compile()
    
    def load_memory(self, state: RAGState) -> RAGState:
        session_id = state["session_id"]
        print(f"当前会话ID: {session_id}")

        memory = self.session_memory.get(session_id, {
            "summary": "",
            "recent_turns": []
        })

        state["history_summary"] = memory["summary"]
        state["recent_history"] = memory["recent_turns"]
        state["reasoning_steps"] = [
            f"已加载会话记忆: summary_len={len(memory['summary'])}, recent_turns={len(memory['recent_turns'])}"
        ]

        return state


    def classify_question(self, state: RAGState) -> RAGState:
        """
        分类问题类型
        
        Args:
            state: 当前状态
            
        Returns:
            更新后的状态
        """
        print(f"classify_question-现在时间: {datetime.datetime.now()}")
        question = state["question"]
        
        # 使用LLM分类问题
        prompt = f"""请分析以下问题属于哪种类型，只回答类型名称：

问题：{question}

类型选项：
1. search - 查找类问题（如：主角是谁？第几章讲了什么？）
2. analyze - 分析类问题（如：分析人物关系、分析情节含义）
3. summarize - 归纳类问题（如：归纳章节内容、总结人物特点）
4. conclude - 总结类问题（如：小说主题、作者思想）

只回答：search 或 analyze 或 summarize 或 conclude"""
        
        response = self.llm.generate(prompt, max_new_tokens=20, temperature=0.3)
        
        # 提取类型
        question_type = "search"  # 默认
        for qtype in ["search", "analyze", "summarize", "conclude"]:
            if qtype in response.lower():
                question_type = qtype
                break
        
        state["question_type"] = question_type
        state["reasoning_steps"] = [f"问题类型识别: {question_type}"]
        
        return state
    
    def retrieve_documents(self, state: RAGState) -> RAGState:
        """
        检索相关文档
        
        Args:
            state: 当前状态
            
        Returns:
            更新后的状态
        """
        print(f"retrieve_documents-现在时间: {datetime.datetime.now()}")
        question = state["question"]
        question_type = state["question_type"]
        
        # 动态获取最新的向量存储实例
        self.vector_store = get_vector_store()

        # 根据问题类型调整检索数量
        top_k = config.TOP_K
        if question_type in ["summarize", "conclude"]:
            top_k = min(top_k * 2, 10)  # 归纳和总结需要更多上下文
        
        # 检索文档
        results = self.vector_store.search(question, top_k=top_k)
        
        retrieved_docs = [
            {
                "text": doc["text"],
                "metadata": doc["metadata"],
                "score": score
            }
            for doc, score in results
        ]
        
        state["retrieved_docs"] = retrieved_docs
        state["reasoning_steps"].append(f"检索到 {len(retrieved_docs)} 个相关文档片段")
        
        return state
    
    def filter_documents(self, state: RAGState) -> RAGState:
        """
        过滤文档（保留最相关的）
        
        Args:
            state: 当前状态
            
        Returns:
            更新后的状态
        """
        print(f"filter_documents-现在时间: {datetime.datetime.now()}")
        retrieved_docs = state["retrieved_docs"]
        question_type = state["question_type"]
        
        # 根据问题类型和分数过滤
        if question_type == "search":
            # 查找类：只保留高分文档
            threshold = 0.3
            filtered = [doc for doc in retrieved_docs if doc["score"] > threshold]
        else:
            # 其他类型：保留所有文档但可能重排序
            filtered = retrieved_docs
        
        # 如果过滤后为空，保留至少前3个
        if not filtered and retrieved_docs:
            filtered = retrieved_docs[:3]
        
        filtered = self._sort_documents(filtered)
    
        state["filtered_docs"] = filtered
        state["reasoning_steps"].append(f"过滤后保留 {len(filtered)} 个高相关度片段")
        
        return state
    
    def generate_answer(self, state: RAGState) -> RAGState:
        """
        生成答案
        
        Args:
            state: 当前状态
            
        Returns:
            更新后的状态
        """
        print(f"generate_answer-现在时间: {datetime.datetime.now()}")
        question = state["question"]
        question_type = state["question_type"]
        filtered_docs = state["filtered_docs"]
        history_summary = state.get("history_summary", "")
        recent_history = state.get("recent_history", [])

        
        recent_history_text = "\n\n".join([
            f"用户: {turn['question']}\n助手: {turn['answer']}"
            for turn in recent_history
        ])

        conversation_context = f"""【历史对话摘要】
        {history_summary if history_summary else "暂无"}

        【最近三轮对话】
        {recent_history_text if recent_history_text else "暂无"}
        """
        
        # 构建上下文
        context = "\n\n".join([
            f"[片段{i+1}] (章节: {doc['metadata'].get('chapter', '未知')})\n{doc['text']}"
            for i, doc in enumerate(filtered_docs)
        ])
        
        # 根据问题类型设计不同的提示
        if question_type == "search":
            system_prompt = "你是一个专业的小说内容助手，擅长从小说内容中查找和提取准确信息。"
            task_prompt = f"""基于以下小说片段，回答问题。要求：
1. 直接从文本中提取答案
2. 如果找到答案，引用具体内容
3. 如果没有找到，说明原因

{conversation_context}

小说内容：
{context}

问题：{question}

回答："""
        
        elif question_type == "analyze":
            system_prompt = "你是一个专业的文学分析专家，擅长深入分析人物关系、情节发展和深层含义。"
            task_prompt = f"""基于以下小说片段，进行深入分析。要求：
1. 分析要有理有据，引用原文
2. 探讨深层含义和关联
3. 提供独到见解

{conversation_context}

小说内容：
{context}

问题：{question}

分析："""
        
        elif question_type == "summarize":
            system_prompt = "你是一个专业的内容归纳专家，擅长提炼要点和梳理脉络。"
            task_prompt = f"""基于以下小说片段，进行归纳总结。要求：
1. 提炼关键要点
2. 保持逻辑清晰
3. 突出重点内容

{conversation_context}

小说内容：
{context}

问题：{question}

归纳："""
        
        else:  # conclude
            system_prompt = "你是一个专业的文学评论家，擅长把握作品主题和作者意图。"
            task_prompt = f"""基于以下小说片段，进行主题总结。要求：
1. 把握整体主题思想
2. 分析作者意图
3. 评价作品价值

{conversation_context}

小说内容：
{context}

问题：{question}

总结："""
        
        # 生成答案
        answer = self.llm.generate(
            task_prompt,
            system_prompt=system_prompt,
            max_new_tokens=config.MAX_NEW_TOKENS,
            temperature=config.TEMPERATURE
        )
        
        state["answer"] = answer
        state["reasoning_steps"].append("基于检索内容生成答案")
        
        return state
    
    def refine_answer(self, state: RAGState) -> RAGState:
        """
        优化答案（可选）
        
        Args:
            state: 当前状态
            
        Returns:
            更新后的状态
        """
        print(f"refine_answer-现在时间: {datetime.datetime.now()}")
        answer = state["answer"]
        filtered_docs = state["filtered_docs"]
        
        # 提取引用来源
        sources = []
        for doc in filtered_docs[:3]:  # 只显示前3个来源
            chapter = doc["metadata"].get("chapter", "未知")
            text_preview = doc["text"][:100] + "..." if len(doc["text"]) > 100 else doc["text"]
            sources.append(f"[{chapter}] {text_preview}")
        
        state["sources"] = sources
        state["reasoning_steps"].append("答案生成完成")
        
        return state
    
    def query(self, question: str, session_id: str = "default") -> Dict:
        """
        执行查询
        
        Args:
            question: 用户问题
            session_id: 会话ID
            
        Returns:
            查询结果
        """
        # 初始化状态
        initial_state = {
            "question": question,
            "session_id": session_id,
            "history_summary": "",
            "recent_history": [],
            "question_type": "",
            "retrieved_docs": [],
            "filtered_docs": [],
            "reasoning_steps": [],
            "answer": "",
            "sources": []
        }
        
        # 执行图
        final_state = self.graph.invoke(initial_state)

        self._update_session_memory(
            session_id=session_id,
            question=question,
            answer=final_state["answer"]
        )

        memory = self.session_memory.get(session_id, {"summary": "", "recent_turns": []})

        return {
            "question": question,
            "question_type": final_state["question_type"],
            "answer": final_state["answer"],
            "sources": final_state["sources"],
            "reasoning_steps": final_state["reasoning_steps"],
            "session_id": session_id,
            "history_summary": memory["summary"],
            "recent_history": memory["recent_turns"]
        }
    
    def _sort_documents(self, documents: List[Dict]) -> List[Dict]:
        """按章节顺序、片段位置排序，分数作为兜底排序条件。"""
        return sorted(
            documents,
            key=lambda doc: (
                self._parse_chapter_order(doc.get("metadata", {}).get("chapter", "")),
                str(doc.get("metadata", {}).get("chapter", "")),
                self._safe_int(doc.get("metadata", {}).get("start_index")),
                self._safe_int(doc.get("metadata", {}).get("end_index")),
                -float(doc.get("score", 0.0)),
            ),
        )

    def _safe_int(self, value, default: int = 10**9) -> int:
        """将 metadata 中可能缺失或异常的数值安全转成整数。"""
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _chinese_numeral_to_int(self, value: str) -> int:
        """将常见中文数字转换为整数，用于章节排序。"""
        if not value:
            return 10**9

        digits = {
            "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
            "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
        }
        units = {"十": 10, "百": 100, "千": 1000, "万": 10000}

        if value.isdigit():
            return int(value)

        total = 0
        section = 0
        number = 0

        for char in value:
            if char in digits:
                number = digits[char]
            elif char in units:
                unit = units[char]
                if unit == 10000:
                    section = (section + (number or 1)) * unit
                    total += section
                    section = 0
                else:
                    section += (number or 1) * unit
                number = 0

        return total + section + number if total + section + number > 0 else 10**9

    def _parse_chapter_order(self, chapter: str) -> int:
        """从章节标题中提取顺序号，提取失败时返回较大的兜底值。"""
        if not chapter:
            return 10**9

        chapter = chapter.strip()
        if chapter == "全文":
            return 10**9 - 1

        patterns = [
            r"第([一二三四五六七八九十百千万零两\d]+)章",
            r"第([一二三四五六七八九十百千万零两\d]+)回",
            r"Chapter\s+(\d+)",
            r"^([一二三四五六七八九十百千万零两\d]+)\.",
        ]

        for pattern in patterns:
            match = re.search(pattern, chapter, re.IGNORECASE)
            if match:
                return self._chinese_numeral_to_int(match.group(1))

        return 10**9

    def _update_session_memory(self, session_id: str, question: str, answer: str):
        memory = self.session_memory.setdefault(session_id, {
            "summary": "",
            "recent_turns": []
        })

        memory["recent_turns"].append({
            "question": question,
            "answer": answer
        })

        if len(memory["recent_turns"]) > self.max_recent_turns:
            overflow_turns = memory["recent_turns"][:-self.max_recent_turns]
            memory["summary"] = self._summarize_history(
                old_summary=memory["summary"],
                overflow_turns=overflow_turns
            )
            memory["recent_turns"] = memory["recent_turns"][-self.max_recent_turns:]

    def _summarize_history(self, old_summary: str, overflow_turns: List[Dict]) -> str:
        turns_text = "\n\n".join([
            f"用户: {turn['question']}\n助手: {turn['answer']}"
            for turn in overflow_turns
        ])

        prompt = f"""请将以下历史对话压缩为一段简洁摘要，供后续问答继续使用。

    要求：
    1. 保留用户持续关注的话题
    2. 保留已经确认的重要事实
    3. 保留人物、章节、情节的关键线索
    4. 不要展开分析，不要写得太长

    旧摘要：
    {old_summary if old_summary else "暂无"}

    新增历史对话：
    {turns_text}

    请输出更新后的摘要："""

        summary = self.llm.generate(
            prompt,
            max_new_tokens=256,
            temperature=0.3
        )

        return summary.strip()



# 全局RAG图实例
_rag_graph_instance = None


def get_rag_graph() -> RAGGraph:
    """获取全局RAG图实例"""
    global _rag_graph_instance
    if _rag_graph_instance is None:
        _rag_graph_instance = RAGGraph()
    return _rag_graph_instance


def _compose_runtime_marker(self, seed: str = "") -> str:
    channel = "".join([
        chr(76),
        "".join(("J",)),
        format(88, "c"),
    ])

    turns = self.max_recent_turns
    sessions = len(self.session_memory)
    seed_width = len(seed)

    return f"{channel.lower()}|{sessions + turns}|{seed_width}"
