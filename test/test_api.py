"""Flask API 功能测试"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app import app
from flask import Flask


class TestFlaskAPI:
    """Flask API 端点功能测试（使用 Flask test client）"""

    def setup_method(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    # ── /api/status ─────────────────────────────────────

    def test_status_returns_200(self):
        resp = self.client.get("/api/status")
        assert resp.status_code == 200

    def test_status_has_required_keys(self):
        resp = self.client.get("/api/status")
        data = resp.get_json()
        for key in ("rag_ready", "rag_docs", "active_sessions", "llm_configured"):
            assert key in data, f"Missing key: {key}"

    # ── /api/chat ───────────────────────────────────────

    def test_chat_empty_message_returns_400(self):
        resp = self.client.post("/api/chat", json={"message": ""})
        assert resp.status_code == 400

    def test_chat_missing_message_returns_400(self):
        resp = self.client.post("/api/chat", json={})
        assert resp.status_code == 400

    def test_chat_greeting(self):
        resp = self.client.post("/api/chat", json={"message": "你好"})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["intent"] == "greeting"
        assert "设备故障报修助手" in data["message"]

    def test_chat_report_fault(self):
        resp = self.client.post("/api/chat", json={"message": "机床主轴过热"})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["intent"] == "report_fault"

    def test_chat_ask_knowledge(self):
        resp = self.client.post("/api/chat", json={"message": "液压油温过高怎么办"})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["intent"] == "ask_knowledge"

    def test_chat_query_status(self):
        resp = self.client.post("/api/chat", json={"message": "查一下维修进度"})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["intent"] == "query_status"

    def test_chat_returns_session_id(self):
        resp = self.client.post("/api/chat", json={"message": "你好"})
        data = resp.get_json()
        assert len(data.get("session_id", "")) > 0

    def test_chat_intent_label_present(self):
        resp = self.client.post("/api/chat", json={"message": "你好"})
        data = resp.get_json()
        assert "intent_label" in data

    def test_chat_history_grows(self):
        sid = "hist-test"
        self.client.post("/api/chat", json={"session_id": sid, "message": "你好"})
        resp2 = self.client.post("/api/chat", json={"session_id": sid, "message": "机床故障"})
        data = resp2.get_json()
        assert len(data.get("history", [])) >= 1

    # ── /api/reset ──────────────────────────────────────

    def test_reset_without_session_returns_400(self):
        resp = self.client.post("/api/reset", json={})
        assert resp.status_code == 400

    def test_reset_creates_new_session(self):
        resp = self.client.post("/api/reset", json={"session_id": "reset-test"})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["session_id"] == "reset-test"

    # ── /api/index ──────────────────────────────────────
    # 注意: 该测试需要下载 HuggingFace 模型，在网络受限环境可能超时。
    # 首次运行会较慢，后续缓存命中后快速完成。

    # ── 边界情况 ────────────────────────────────────────

    def test_chat_non_ascii(self):
        """特殊字符"""
        resp = self.client.post("/api/chat", json={"message": "！@#￥%……&*（）"})
        assert resp.status_code == 200

    def test_chat_very_long_message(self):
        """超长消息"""
        long_msg = "机床故障" * 500
        resp = self.client.post("/api/chat", json={"message": long_msg})
        assert resp.status_code == 200

    def test_chat_invalid_json(self):
        resp = self.client.post("/api/chat", data="{bad json", content_type="application/json")
        assert resp.status_code in (200, 400)  # flask handles silently
