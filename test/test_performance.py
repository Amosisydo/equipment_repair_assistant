"""性能基准测试"""

import sys
import time
import statistics
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.intent_router import IntentRouter
from modules.rag_engine import RAGEngine
from modules.dialogue_manager import DialogueManager
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from app import app as flask_app


class TestPerformance:
    """各模块性能基准测试"""

    def setup_method(self):
        self.ir = IntentRouter()
        self.dm = DialogueManager()
        self.re = RAGEngine()
        self.test_data = {
            "greeting": [("你好",), ("早上好",), ("您好",)],
            "report_fault": [
                ("机床主轴过热报警",),
                ("三号空压机异响",),
                ("液压管路漏油",),
                ("断路器跳闸",),
                ("触摸屏死机",),
            ],
            "ask_knowledge": [
                ("液压油温过高怎么办",),
                ("变频器报警原因",),
                ("主轴过热排查步骤",),
            ],
            "query_status": [
                ("查一下维修进度",),
                ("上次报修怎么样了",),
            ],
            "other": [
                ("今天天气不错",),
            ],
        }

    def _measure_time(self, func, *args, iterations=20) -> dict:
        times = []
        for _ in range(iterations):
            start = time.perf_counter()
            func(*args)
            elapsed = time.perf_counter() - start
            times.append(elapsed * 1000)  # ms
        return {
            "min_ms": round(min(times), 3),
            "max_ms": round(max(times), 3),
            "avg_ms": round(statistics.mean(times), 3),
            "median_ms": round(statistics.median(times), 3),
            "p95_ms": round(sorted(times)[int(len(times) * 0.95)], 3),
        }

    # ── Intent Router 性能 ──────────────────────────────

    def test_intent_router_throughput(self):
        results = {}
        for intent, cases in self.test_data.items():
            times = []
            for case in cases:
                for _ in range(15):
                    start = time.perf_counter()
                    self.ir.classify(case[0])
                    times.append((time.perf_counter() - start) * 1000)
            results[intent] = {
                "avg_ms": round(statistics.mean(times), 3),
                "qps": round(1000 / statistics.mean(times) * len(cases), 1),
            }
        total_avg = statistics.mean([r["avg_ms"] for r in results.values()])
        assert total_avg < 10, f"Intent router too slow: avg {total_avg}ms"

    def test_entity_extraction_speed(self):
        texts = ["一车间数控机床主轴过热", "二号线液压站压力不足", "三号电柜断路器跳闸"]
        self._measure_time(lambda: [self.ir._extract_entities(t) for t in texts], iterations=30)
        # 仅做记录，不设硬性阈值

    # ── Dialogue Manager 性能 ───────────────────────────

    def test_dialogue_full_flow(self):
        """完整报修流程计时"""
        sid = "perf-df"

        def full_flow():
            self.dm.process(sid, "我要报修", "report_fault", {})
            self.dm.process(sid, "数控机床", "report_fault", {"equipment_name": "数控机床"})
            self.dm.process(sid, "主轴过热温度80度", "report_fault", {"fault_description": "主轴过热"})
            self.dm.process(sid, "一车间", "report_fault", {"location": "一车间"})
            self.dm.process(sid, "张三", "report_fault", {"reporter": "张三"})

        stats = self._measure_time(full_flow, iterations=50)
        assert stats["avg_ms"] < 20, f"Full flow too slow: avg {stats['avg_ms']}ms"

    def test_multi_session_isolation(self):
        """多会话不会串数据"""
        sid_a, sid_b = "ms-a", "ms-b"
        # 先重置，确保干净状态
        self.dm._sessions.pop(sid_a, None)
        self.dm._sessions.pop(sid_b, None)
        for i in range(5):
            self.dm.process(sid_a, f"msg{i}", "greeting", {})
            self.dm.process(sid_b, f"msg{i}", "report_fault",
                            {"equipment_name": "设备B"})
        state_a = self.dm.get_session(sid_a)
        state_b = self.dm.get_session(sid_b)
        assert state_a is not None
        assert state_b is not None
        assert state_a.session_id != state_b.session_id
        assert state_b.collected.get("equipment_name") == "设备B"

    # ── RAG Engine 性能 ────────────────────────────────

    def test_chunking_speed(self):
        raw = "### 条目\n" + ("A\nB\nC\n" * 200)
        stats = self._measure_time(self.re._chunk_text, raw, iterations=20)
        assert stats["avg_ms"] < 50, f"Chunking too slow: avg {stats['avg_ms']}ms"

    def test_fallback_answer_speed(self):
        results = [{"content": "x" * 200, "score": 0.9} for _ in range(10)]

        def call():
            self.re._fallback_answer("测试查询", results)

        stats = self._measure_time(call, iterations=50)
        assert stats["avg_ms"] < 5, f"Fallback too slow: avg {stats['avg_ms']}ms"

    # ── Flask API 性能 ────────────────────────────────

    def test_api_status_latency(self):
        flask_app.config["TESTING"] = True
        client = flask_app.test_client()

        times = []
        for _ in range(30):
            start = time.perf_counter()
            client.get("/api/status")
            times.append((time.perf_counter() - start) * 1000)

        avg = statistics.mean(times)
        assert avg < 50, f"Status endpoint too slow: avg {avg}ms"

    def test_api_chat_latency_rule_mode(self):
        flask_app.config["TESTING"] = True
        client = flask_app.test_client()

        times_rf = []
        times_greet = []
        for msg, bucket in [("你好", times_greet), ("机床故障", times_rf)]:
            for _ in range(15):
                start = time.perf_counter()
                client.post("/api/chat", json={"message": msg})
                bucket.append((time.perf_counter() - start) * 1000)

        avg_rf = statistics.mean(times_rf)
        avg_greet = statistics.mean(times_greet)
        assert avg_rf < 200, f"Report fault API too slow: avg {avg_rf}ms"
        assert avg_greet < 200, f"Greeting API too slow: avg {avg_greet}ms"
