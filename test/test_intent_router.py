"""意图识别模块测试"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.intent_router import IntentRouter


class TestIntentRouter:
    """IntentRouter 功能测试（规则模式）"""

    def setup_method(self):
        self.router = IntentRouter()

    # ── 报修意图 ────────────────────────────────────────

    def test_report_fault_explicit(self):
        """显式报修关键词"""
        r = self.router.classify("我要报修一台设备")
        assert r["intent"] == "report_fault", f"Expected report_fault, got {r['intent']}"
        assert r["confidence"] >= 0.5

    def test_report_fault_malfunction(self):
        """故障描述"""
        r = self.router.classify("机床主轴过热报警了")
        assert r["intent"] == "report_fault", f"Expected report_fault, got {r['intent']}"

    def test_report_fault_abnormal_sound(self):
        """异响描述"""
        r = self.router.classify("三号空压机有异响")
        assert r["intent"] == "report_fault"

    def test_report_fault_leak(self):
        """漏油描述"""
        r = self.router.classify("液压管路漏油")
        assert r["intent"] == "report_fault"

    def test_report_fault_trip(self):
        """跳闸描述"""
        r = self.router.classify("断路器跳闸了")
        assert r["intent"] == "report_fault"

    def test_report_fault_overheat(self):
        """过热描述"""
        r = self.router.classify("电机过热")
        assert r["intent"] == "report_fault"

    def test_report_fault_freeze(self):
        """死机描述"""
        r = self.router.classify("触摸屏死机了")
        assert r["intent"] == "report_fault"

    def test_report_fault_smoke(self):
        """冒烟描述"""
        r = self.router.classify("电柜冒烟了")
        assert r["intent"] == "report_fault"

    # ── 查询意图 ────────────────────────────────────────

    def test_query_status_explicit(self):
        """显式查询"""
        r = self.router.classify("查一下维修进度")
        assert r["intent"] == "query_status"

    def test_query_status_progress(self):
        """进度询问"""
        r = self.router.classify("上次报修怎么样了")
        assert r["intent"] == "query_status"

    # ── 知识咨询意图 ────────────────────────────────────

    def test_ask_knowledge_reason(self):
        """询问原因"""
        r = self.router.classify("变频器报警是什么原因")
        assert r["intent"] == "ask_knowledge"

    def test_ask_knowledge_solution(self):
        """询问怎么办"""
        r = self.router.classify("液压油温过高怎么办")
        assert r["intent"] == "ask_knowledge"

    def test_ask_knowledge_steps(self):
        """询问排查步骤"""
        r = self.router.classify("主轴过热的排查步骤")
        assert r["intent"] == "ask_knowledge"

    # ── 问候意图 ────────────────────────────────────────

    def test_greeting_hello(self):
        r = self.router.classify("你好")
        assert r["intent"] == "greeting"

    def test_greeting_morning(self):
        r = self.router.classify("早上好")
        assert r["intent"] == "greeting"

    def test_greeting_hi(self):
        r = self.router.classify("hi")
        assert r["intent"] == "greeting"

    # ── 其他意图 ────────────────────────────────────────

    def test_other_irrelevant(self):
        r = self.router.classify("今天天气不错")
        assert r["intent"] == "other"

    # ── 实体提取 ────────────────────────────────────────

    def test_extract_equipment_name(self):
        r = self.router._extract_entities("数控机床加工精度超差")
        assert "数控机床" in r.get("equipment_name", "")

    def test_extract_location(self):
        r = self.router._extract_entities("二车间三号产线的输送带有异响")
        assert r.get("location", "") != ""

    def test_extract_fault_description(self):
        r = self.router._extract_entities("主轴过热报警")
        fault = r.get("fault_description", "")
        assert "过热" in fault or "主轴" in fault

    # ── 边界情况 ────────────────────────────────────────

    def test_empty_input(self):
        r = self.router.classify("")
        assert r["intent"] == "other"

    def test_very_long_input(self):
        long_text = "机床" * 100
        r = self.router.classify(long_text)
        assert r["intent"] in ("report_fault", "other")

    def test_mixed_intent_with_greeting(self):
        """混合意图，问候优先"""
        r = self.router.classify("你好，我想报修")
        assert r["intent"] in ("greeting", "report_fault")

    # ── 路由 ────────────────────────────────────────────

    def test_route_report_fault(self):
        assert self.router.route("report_fault") == "dialogue_manager"

    def test_route_ask_knowledge(self):
        assert self.router.route("ask_knowledge") == "rag_engine"

    def test_route_query_status(self):
        assert self.router.route("query_status") == "rag_engine"

    def test_route_greeting(self):
        assert self.router.route("greeting") == "dialogue_manager"

    def test_route_other(self):
        assert self.router.route("other") == "dialogue_manager"
