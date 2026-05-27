"""RAG 知识库检索模块测试"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.rag_engine import RAGEngine


class TestRAGEngine:
    """RAGEngine 功能测试"""

    def setup_method(self):
        self.engine = RAGEngine()
        self.engine._embeddings = None  # avoid auto-init

    # ── 文本切分 ────────────────────────────────────────

    def test_chunk_text_not_empty(self):
        raw = (
            "### 1.1 主轴过热\n"
            "- 症状: 主轴温度过高\n"
            "- 原因: 轴承润滑不良\n"
            "- 解决: 补充润滑脂\n"
        )
        chunks = self.engine._chunk_text(raw)
        assert len(chunks) > 0
        assert any("主轴" in c for c in chunks)

    def test_chunk_text_with_comment(self):
        """应跳过 # 注释行"""
        raw = (
            "# 这是注释\n"
            "### 1.1 测试\n"
            "内容正文"
        )
        chunks = self.engine._chunk_text(raw)
        assert any("内容" in c for c in chunks)

    def test_chunk_text_splits_long_sections(self):
        raw = "### 长条目\n症状: 主轴温度过高超过允许范围\n原因: 轴承润滑不良\n" * 15
        chunks = self.engine._chunk_text(raw)
        assert len(chunks) >= 2

    def test_chunk_text_handles_varied_content(self):
        # 每个条目长度 > 20，且数量足够不会被 fallback 合并
        raw = ("### 项目一\n内容正文描述足够长超过20个字符避免被过滤\n" * 6 +
               "### 项目二\n更多内容描述信息超过最低长度避免被过滤\n" * 6)
        chunks = self.engine._chunk_text(raw)
        assert len(chunks) >= 1

    # ── 检索 ────────────────────────────────────────────

    def test_retrieve_returns_empty_when_not_ready(self):
        results = self.engine.retrieve("测试查询")
        assert results == []

    # ── 问答 ────────────────────────────────────────────

    def test_query_returns_fallback_when_no_results(self):
        result = self.engine.query("不存在的查询")
        assert "answer" in result
        assert result["sources"] == []

    def test_fallback_answer_contains_chunks(self):
        results = [{"content": "测试内容", "score": 0.9}]
        answer = self.engine._fallback_answer("测试", results)
        assert "测试内容" in answer

    def test_fallback_answer_has_suggestion(self):
        results = [{"content": "a", "score": 0.5}]
        answer = self.engine._fallback_answer("", results)
        assert "报修单" in answer

    # ── 进度查询 ────────────────────────────────────────

    def test_query_repair_status_has_expected_fields(self):
        msg = self.engine.query_repair_status("CNC-001")
        assert "数控机床" in msg
        assert "维修中" in msg
        assert "张工" in msg
