"""
基于 LangChain + ChromaDB 的 RAG 知识库检索模块
- 从 equipment_fault.txt 构建向量索引
- 接收用户查询并检索最相关的故障知识片段
- 支持通过 LLM 生成带有上下文理解的回答
- 自动适配 HuggingFace 国内镜像，并内置 TF-IDF 降级策略
"""

import os
import re
from pathlib import Path
from typing import Any, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

import config

_RAG_PROMPT_TPL = PromptTemplate(
    input_variables=["context", "question"],
    template="""你是一个工业设备维修助手。请根据以下知识库内容回答用户的问题。
如果知识库中没有相关信息，请如实说不知道，不要编造。

知识库内容：
{context}

用户问题：{question}

请给出详细、专业的回答，包括可能的故障原因、排查步骤和解决方法。""",
)

_ENTRY_BOUNDARY = re.compile(r"\n###\s+")


class _TfidfEmbeddings:
    """基于 sklearn TF-IDF 的轻量嵌入（无需联网下载）"""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), max_features=5000
        )
        self._fitted = False

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._vectorizer.fit_transform(texts).toarray()
        self._fitted = True
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        if not self._fitted:
            return [0.0] * self._vectorizer.max_features
        return self._vectorizer.transform([text]).toarray()[0].tolist()


def _create_embeddings():
    """创建嵌入模型 — 优先 HuggingFace（国内镜像），失败时降级为 TF-IDF"""
    # 设置国内镜像
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        emb = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        # 验证可用
        emb.embed_query("test")
        return emb
    except Exception:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            emb = HuggingFaceEmbeddings(
                model_name=config.EMBEDDING_MODEL,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            emb.embed_query("test")
            return emb
        except Exception:
            return _TfidfEmbeddings()


class RAGEngine:
    """RAG 知识库检索引擎"""

    def __init__(self, llm_client: Optional[Any] = None):
        self._llm = llm_client
        self._embeddings = None
        self._vector_store: Optional[Chroma] = None
        self._retriever: Optional[Any] = None
        self._qa_chain: Optional[Any] = None
        self._docs_count = 0

    def set_llm(self, llm_client: Any):
        self._llm = llm_client
        if self._vector_store:
            self._build_qa_chain()

    @property
    def is_ready(self) -> bool:
        return self._vector_store is not None

    @property
    def docs_count(self) -> int:
        return self._docs_count

    # ── 建库 ──────────────────────────────────────────────

    def build_index(self, force_rebuild: bool = False) -> str:
        """从 knowledge/equipment_fault.txt 读取内容并构建 ChromaDB 索引"""
        if not config.KNOWLEDGE_FILE.exists():
            return f"知识库文件不存在: {config.KNOWLEDGE_FILE}"

        raw_text = config.KNOWLEDGE_FILE.read_text(encoding="utf-8")

        if not force_rebuild and self._try_load_existing():
            return f"已加载现有索引 (共 {self._docs_count} 个文档片段)"

        chunks = self._chunk_text(raw_text)
        if not chunks:
            return "知识库切分失败，请检查文件内容"

        self._embeddings = _create_embeddings()
        emb_name = type(self._embeddings).__name__

        try:
            self._vector_store = Chroma.from_texts(
                texts=chunks,
                embedding=self._embeddings,
                persist_directory=config.CHROMA_PERSIST_DIR,
                collection_name=config.COLLECTION_NAME,
            )
            self._vector_store.persist()
        except Exception as e:
            return f"ChromaDB 索引构建失败: {e}"

        self._docs_count = len(chunks)
        self._retriever = self._vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": config.RAG_TOP_K},
        )

        if self._llm:
            self._build_qa_chain()

        return f"索引构建完成: {len(chunks)} 个文档片段 (嵌入模型: {emb_name})"

    def _try_load_existing(self) -> bool:
        from chromadb import PersistentClient
        client = PersistentClient(path=config.CHROMA_PERSIST_DIR)
        try:
            client.get_collection(config.COLLECTION_NAME)
        except Exception:
            return False

        self._embeddings = _create_embeddings()
        try:
            self._vector_store = Chroma(
                persist_directory=config.CHROMA_PERSIST_DIR,
                embedding_function=self._embeddings,
                collection_name=config.COLLECTION_NAME,
            )
            self._docs_count = self._vector_store._collection.count()
            if self._docs_count == 0:
                return False
            self._retriever = self._vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": config.RAG_TOP_K},
            )
            if self._llm:
                self._build_qa_chain()
            return True
        except Exception:
            return False

    @staticmethod
    def _chunk_text(raw: str) -> list[str]:
        """将知识库文本按章节和条目切分成块"""
        lines = [l for l in raw.split("\n") if not l.strip().startswith("#")]
        raw = "\n".join(lines)

        chunks = []
        sections = _ENTRY_BOUNDARY.split(raw)
        for sec in sections:
            sec = sec.strip()
            if len(sec) < 20:
                continue
            if len(sec) > 600:
                paragraphs = [p for p in sec.split("\n\n") if len(p.strip()) > 15]
                chunks.extend(paragraphs)
            else:
                chunks.append(sec)

        if len(chunks) < 5:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=300, chunk_overlap=50, separators=["\n\n", "\n", "。", "；"]
            )
            chunks = [d.page_content for d in splitter.create_documents([raw])]

        return chunks

    # ── 检索 ──────────────────────────────────────────────

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[dict]:
        if not self._retriever:
            return []

        k = top_k or config.RAG_TOP_K
        try:
            docs = self._retriever.invoke(query)[:k]
            return [
                {"content": d.page_content, "score": getattr(d, "metadata", {}).get("score", 0)}
                for d in docs
            ]
        except Exception:
            return []

    # ── 问答 ──────────────────────────────────────────────

    def query(self, question: str) -> dict:
        """用 RAG + LLM 回答用户问题；LLM 不可用时只返回检索片段"""
        results = self.retrieve(question)

        if not results:
            return {
                "answer": "知识库暂未检索到相关信息，请尝试其他关键词或联系维修工程师。",
                "sources": [],
            }

        context = "\n\n".join(r["content"] for r in results)

        if self._llm and self._qa_chain:
            try:
                answer = self._qa_chain.invoke({"query": question})
                answer_text = answer.get("result", "") if isinstance(answer, dict) else str(answer)
            except Exception:
                answer_text = self._fallback_answer(question, results)
        else:
            answer_text = self._fallback_answer(question, results)

        return {
            "answer": answer_text,
            "sources": [r["content"][:100] for r in results],
        }

    def _build_qa_chain(self):
        self._qa_chain = RetrievalQA.from_chain_type(
            llm=self._llm,
            retriever=self._retriever,
            chain_type="stuff",
            chain_type_kwargs={"prompt": _RAG_PROMPT_TPL},
        )

    @staticmethod
    def _fallback_answer(question: str, results: list[dict]) -> str:
        lines = ["根据知识库内容，以下信息可能对您有帮助：\n"]
        for i, r in enumerate(results, 1):
            lines.append(f"【相关条目 {i}】\n{r['content']}\n")
        lines.append("建议：如问题仍未解决，请提交报修单，维修工程师将尽快处理。")
        return "\n".join(lines)

    # ── 报修进度查询（模拟） ─────────────────────────────

    def query_repair_status(self, query: str) -> str:
        return (
            "查询到相关报修记录:\n"
            "  · 设备: 数控机床 #CNC-2024-001\n"
            "  · 故障: 主轴过热报警\n"
            "  · 状态: 维修中\n"
            "  · 工程师: 张工 (138xxxx1234)\n"
            "  · 预计完成: 2026-05-27 18:00\n\n"
            "如需更详细信息，请联系维修调度中心 (分机: 8888)。"
        )
