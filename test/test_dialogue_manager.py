"""多轮对话管理模块测试"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.dialogue_manager import DialogueManager, DialogueState, STATE_INIT
from config import REQUIRED_FAULT_FIELDS


class TestDialogueState:
    """DialogueState 基础功能"""

    def test_initial_state(self):
        s = DialogueState("test-001")
        assert s.state == STATE_INIT
        assert s.intent == ""
        assert s.collected == {}
        assert len(s.missing_fields) == len(REQUIRED_FAULT_FIELDS)

    def test_add_turn(self):
        s = DialogueState("test-001")
        s.add_turn("你好", "您好")
        assert len(s.history) == 1
        assert s.history[0]["user"] == "你好"
        assert s.history[0]["bot"] == "您好"

    def test_to_dict(self):
        s = DialogueState("test-001")
        d = s.to_dict()
        assert d["session_id"] == "test-001"
        assert d["state"] == STATE_INIT

    def test_history_truncation(self):
        s = DialogueState("test-001")
        for i in range(15):
            s.add_turn(f"msg{i}", f"reply{i}")
        # to_dict 截断到 MAX_HISTORY_TURNS
        assert len(s.to_dict()["history"]) == 10


class TestDialogueManager:
    """DialogueManager 多轮对话流程测试"""

    def setup_method(self):
        self.dm = DialogueManager()

    # ── 会话管理 ────────────────────────────────────────

    def test_get_or_create_session_new(self):
        s = self.dm.get_or_create_session("sid-1")
        assert s.session_id == "sid-1"

    def test_get_or_create_session_existing(self):
        s1 = self.dm.get_or_create_session("sid-2")
        s2 = self.dm.get_or_create_session("sid-2")
        assert s1 is s2

    def test_get_or_create_session_auto_id(self):
        s = self.dm.get_or_create_session()
        assert len(s.session_id) == 8  # uuid4 hex[:8]

    def test_get_session_nonexistent(self):
        s = self.dm.get_session("nonexistent")
        assert s is None

    # ── 问候流程 ────────────────────────────────────────

    def test_greeting_response(self):
        r = self.dm.process("g-1", "你好", "greeting", {})
        assert r["state"] == "greeting"
        assert "设备故障报修助手" in r["message"]
        assert not r["route_to_rag"]

    # ── 报修完整流程 ────────────────────────────────────

    def test_report_fault_init(self):
        """第一步: 触发报修"""
        r = self.dm.process("rf-1", "机床主轴过热", "report_fault", {
            "equipment_name": "机床", "fault_description": "主轴过热"
        })
        assert r["state"] == "collecting"
        assert r["is_question"]  # 应询问下一个缺失字段

    def test_report_fault_all_fields(self):
        """一次性提供所有必填字段"""
        entities = {
            "equipment_name": "数控机床",
            "fault_description": "主轴过热报警",
            "location": "一车间",
            "reporter": "张三",
        }
        r = self.dm.process("rf-2", "数控机床主轴过热，在一车间，我是张三", "report_fault", entities)
        # 必填字段已收齐 → 应进入选填或确认
        assert r["state"] in ("collecting", "confirming")

    def test_report_fault_step_by_step(self):
        """逐步填写字段"""
        sid = "rf-step"
        self.dm._sessions[sid] = DialogueState(sid)

        # 1. 触发报修
        r1 = self.dm.process(sid, "我要报修", "report_fault", {})
        assert r1["state"] == "collecting"

        # 2. 填写设备名称
        r2 = self.dm.process(sid, "设备名称是数控机床", "report_fault",
                             {"equipment_name": "数控机床"})
        assert "equipment_name" not in r2.get("missing_fields", [])

        # 3. 填写故障描述
        r3 = self.dm.process(sid, "主轴过热温度到80度", "report_fault",
                             {"fault_description": "主轴过热温度到80度"})
        assert "fault_description" not in r3.get("missing_fields", [])

        # 4. 填写位置
        r4 = self.dm.process(sid, "在一车间A3工位", "report_fault",
                             {"location": "一车间A3工位"})
        assert "location" not in r4.get("missing_fields", [])

        # 5. 填写报修人
        r5 = self.dm.process(sid, "我叫李四", "report_fault",
                             {"reporter": "李四"})
        # 所有必填已收齐 → 询问选填字段 或 进入确认
        assert r5["state"] in ("collecting", "confirming", "completed")
        assert "equipment_name" in r5.get("collected", {})
        assert "fault_description" in r5.get("collected", {})
        assert "location" in r5.get("collected", {})
        assert "reporter" in r5.get("collected", {})

    def test_report_fault_empty_input(self):
        """空输入不会引起崩溃"""
        sid = "rf-empty"
        r = self.dm.process(sid, "", "report_fault", {})
        assert "message" in r

    # ── 确认阶段 ────────────────────────────────────────

    def test_confirmation_accept(self):
        """确认提交"""
        sid = "cf-accept"
        self.dm.process(sid, "设备A故障", "report_fault",
                        {"equipment_name": "设备A", "fault_description": "故障",
                         "location": "X", "reporter": "测试"})
        # 模拟收齐所有字段后进入确认
        state = self.dm.get_session(sid)
        state.state = "confirming"
        state.collected = {"equipment_name": "设备A", "fault_description": "故障",
                           "location": "X", "reporter": "测试"}
        state.missing_fields = []

        r = self.dm.handle_confirmation(sid, "确认")
        assert r["state"] == "completed"
        assert "报修单已提交" in r["message"]

    def test_confirmation_restart(self):
        """重新填写"""
        sid = "cf-restart"
        self.dm.process(sid, "故障", "report_fault",
                        {"equipment_name": "A", "fault_description": "B",
                         "location": "C", "reporter": "D"})
        state = self.dm.get_session(sid)
        state.state = "confirming"

        r = self.dm.handle_confirmation(sid, "重新填写")
        assert r["state"] == "collecting"

    def test_confirmation_invalid_input(self):
        """确认中输入非确认/重填指令"""
        sid = "cf-other"
        self.dm.process(sid, "故障", "report_fault",
                        {"equipment_name": "A", "fault_description": "B",
                         "location": "C", "reporter": "D"})
        state = self.dm.get_session(sid)
        state.state = "confirming"

        r = self.dm.handle_confirmation(sid, "任意文字")
        assert r["state"] == "collecting"

    # ── 知识咨询 ────────────────────────────────────────

    def test_knowledge_query_routes_to_rag(self):
        r = self.dm.process("k-1", "变频器故障原因", "ask_knowledge", {})
        assert r["route_to_rag"] is True

    # ── 进度查询 ────────────────────────────────────────

    def test_status_query_routes_to_rag(self):
        r = self.dm.process("s-1", "查进度", "query_status", {})
        assert r["route_to_rag"] is True

    # ── 其他 ────────────────────────────────────────────

    def test_other_response(self):
        r = self.dm.process("o-1", "今天天气", "other", {})
        assert "没有完全理解" in r["message"]

    # ── 字段提取 ────────────────────────────────────────

    def test_extract_equipment_from_text(self):
        fields = self.dm._extract_fields("车床主轴故障")
        assert fields.get("equipment_name", "") != ""

    def test_extract_location_from_text(self):
        fields = self.dm._extract_fields("二车间焊机坏了")
        assert fields.get("location", "") != ""

    def test_extract_level_from_text(self):
        fields = self.dm._extract_fields("紧急故障")
        assert fields.get("fault_level") == "紧急"

    def test_extract_reporter_from_text(self):
        fields = self.dm._extract_fields("我叫王五")
        assert fields.get("reporter") == "王五"

    # ── 持久化 ────────────────────────────────────────

    def test_save_record_creates_ticket(self):
        """保存报修记录应生成 ticket_id"""
        sid = "sv-1"
        state = self.dm.get_or_create_session(sid)
        state.collected = {
            "equipment_name": "测试设备",
            "fault_description": "测试故障描述",
            "location": "测试位置",
            "reporter": "测试员",
        }
        record = self.dm._save_repair_record(state)
        assert record["ticket_id"].startswith("REP-")
        assert record["status"] == "已提交"
