"""
多轮对话管理模块
- 管理报修流程的状态机
- 逐步收集报修所需字段
- 生成最终的结构化报修单
"""

import re
import sqlite3
import json
import uuid
from datetime import datetime
from typing import Optional

import config

# ── 状态定义 ─────────────────────────────────────────────

STATE_INIT = "init"
STATE_COLLECTING = "collecting"
STATE_CONFIRMING = "confirming"
STATE_COMPLETED = "completed"
STATE_ASKING_KNOWLEDGE = "asking_knowledge"
STATE_QUERYING_STATUS = "querying_status"
STATE_GREETING = "greeting"
STATE_OTHER = "other"

# 字段 -> 提问话术
FIELD_QUESTIONS = {
    "equipment_name": "请提供设备名称（设备型号或编号）：",
    "fault_description": "请描述故障现象（发生时间、具体表现）：",
    "location": "请提供设备所在位置（车间/产线/工位）：",
    "reporter": "请提供您的姓名或工号：",
    "contact": "请提供联系方式（电话/分机号，选填）：",
    "equipment_number": "请提供设备编号（选填）：",
    "fault_level": "请选择故障等级（紧急/高/中/低，选填）：",
}

FIELD_VALIDATORS = {
    "equipment_name": lambda v: bool(v.strip()) if v else False,
    "fault_description": lambda v: len(v.strip()) >= 4 if v else False,
    "location": lambda v: bool(v.strip()) if v else False,
    "reporter": lambda v: bool(v.strip()) if v else False,
}

# ── 对话状态 ─────────────────────────────────────────────


class DialogueState:
    """单个对话回合的状态"""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.state = STATE_INIT
        self.intent = ""
        self.collected = {}  # 已收集字段
        self.missing_fields = list(config.REQUIRED_FAULT_FIELDS)
        self.optional_fields = list(config.OPTIONAL_FAULT_FIELDS)
        self.collected_optionals = []
        self.history = []  # [{"user": ..., "bot": ...}]
        self.created_at = datetime.now()
        self.updated_at = datetime.now()

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "state": self.state,
            "intent": self.intent,
            "collected": self.collected,
            "missing_fields": self.missing_fields,
            "history": self.history[-config.MAX_HISTORY_TURNS:],
        }

    def add_turn(self, user_msg: str, bot_msg: str):
        self.history.append({"user": user_msg, "bot": bot_msg})
        self.updated_at = datetime.now()


# ── 对话管理器 ───────────────────────────────────────────


class DialogueManager:
    """多轮对话管理器，驱动报修流程的状态机"""

    def __init__(self):
        self._sessions: dict[str, DialogueState] = {}
        self._db_conn: Optional[sqlite3.Connection] = None

    def get_or_create_session(self, session_id: Optional[str] = None) -> DialogueState:
        if not session_id:
            session_id = str(uuid.uuid4())[:8]
        if session_id not in self._sessions:
            self._sessions[session_id] = DialogueState(session_id)
        return self._sessions[session_id]

    def get_session(self, session_id: str) -> Optional[DialogueState]:
        return self._sessions.get(session_id)

    # ── 核心处理 ─────────────────────────────────────────

    def process(self, session_id: str, user_input: str, intent: str, entities: dict) -> dict:
        """处理用户输入，返回回复"""
        state = self.get_or_create_session(session_id)

        # 存储意图
        state.intent = intent

        # 如果已有历史，将 intent 持久化
        if not state.history:
            pass

        if intent == "report_fault":
            return self._handle_report_fault(state, user_input, entities)
        elif intent == "ask_knowledge":
            return self._handle_ask_knowledge(state, user_input, entities)
        elif intent == "query_status":
            return self._handle_query_status(state, user_input)
        elif intent == "greeting":
            return self._handle_greeting(state)
        else:
            return self._handle_other(state)

    def _handle_report_fault(self, state: DialogueState, user_input: str, entities: dict) -> dict:
        """报修流程 — 逐步收集信息"""
        if state.state == STATE_INIT:
            state.state = STATE_COLLECTING
            state.collected = {}
            state.missing_fields = list(config.REQUIRED_FAULT_FIELDS)
            state.collected_optionals = []

        # 合并 IntentRouter 和本地提取的实体
        extracted = self._extract_fields(user_input)
        for field, value in extracted.items():
            if value and field in state.missing_fields:
                state.collected[field] = value
                state.missing_fields.remove(field)
        for field, value in entities.items():
            if value and field in state.missing_fields:
                state.collected[field] = value
                state.missing_fields.remove(field)

        # 检查必填字段
        if state.missing_fields:
            next_field = state.missing_fields[0]
            question = FIELD_QUESTIONS.get(next_field, f"请提供{next_field}: ")
            # 如果用户刚才的输入有部分匹配但不够完整，告知
            if extracted.get(next_field):
                question = f"您输入的似乎不完整，{question}"
            return self._build_response(state, question, is_question=True)

        # 所有必填字段已收齐，询问选填
        for opt in state.optional_fields:
            if opt not in state.collected and opt not in state.collected_optionals:
                state.collected_optionals.append(opt)
                question = FIELD_QUESTIONS.get(opt, f"请提供{opt}: ")
                return self._build_response(state, question, is_question=True)

        # 进入确认阶段
        state.state = STATE_CONFIRMING
        summary = self._build_summary(state.collected)
        return self._build_response(
            state,
            f"请确认以下报修信息：\n\n{summary}\n\n输入「确认」提交报修单，或输入「重新填写」重新开始。",
            is_question=True,
        )

    def _handle_ask_knowledge(self, state: DialogueState, user_input: str, entities: dict) -> dict:
        state.state = STATE_ASKING_KNOWLEDGE
        # RAG 查询由 app 层完成，这里只返回路由信号
        return self._build_response(state, "", route_to_rag=True)

    def _handle_query_status(self, state: DialogueState, user_input: str) -> dict:
        state.state = STATE_QUERYING_STATUS
        return self._build_response(state, "", route_to_rag=True)

    def _handle_greeting(self, state: DialogueState) -> dict:
        state.state = STATE_GREETING
        msg = (
            "您好！我是设备故障报修助手，可以帮您：\n\n"
            "1. 报修设备故障 — 告诉我设备异常情况，我帮您生成标准报修单\n"
            "2. 查询报修进度 — 查看已有报修的处理状态\n"
            "3. 设备故障咨询 — 查询常见故障原因和排查方法\n\n"
            "请问有什么可以帮助您的？"
        )
        return self._build_response(state, msg)

    def _handle_other(self, state: DialogueState) -> dict:
        state.state = STATE_OTHER
        msg = (
            "抱歉，我没有完全理解您的意思。您可以：\n\n"
            "• 报修故障，比如「机床主轴过热」\n"
            "• 查询进度，比如「查一下报修进度」\n"
            "• 咨询知识，比如「液压油温过高怎么办」\n"
            "• 或输入「帮助」查看所有功能"
        )
        return self._build_response(state, msg)

    # ── 确认处理 ─────────────────────────────────────────

    def handle_confirmation(self, session_id: str, user_input: str) -> dict:
        """处理确认阶段的输入"""
        state = self.get_session(session_id)
        if not state or state.state != STATE_CONFIRMING:
            return self.process(session_id, user_input, "report_fault", {})

        text = user_input.strip()
        if "确认" in text or "提交" in text or "是" == text:
            record = self._save_repair_record(state)
            state.state = STATE_COMPLETED
            msg = (
                f"✅ 报修单已提交！\n\n"
                f"   报修编号: {record['ticket_id']}\n"
                f"   设备: {record['equipment_name']}\n"
                f"   故障: {record['fault_description']}\n\n"
                f"维修工程师将尽快处理，请保持通讯畅通。"
            )
            return self._build_response(state, msg)
        elif "重新" in text or "重填" in text or "修改" in text:
            # 重置流程
            state.state = STATE_INIT
            state.collected = {}
            state.missing_fields = list(config.REQUIRED_FAULT_FIELDS)
            return self._handle_report_fault(state, "", {})
        else:
            # 尝试作为字段更新处理
            state.state = STATE_COLLECTING
            return self._handle_report_fault(state, text, {})

    def _build_summary(self, data: dict) -> str:
        labels = {
            "equipment_name": "设备名称",
            "fault_description": "故障描述",
            "location": "所在位置",
            "reporter": "报修人",
            "contact": "联系方式",
            "equipment_number": "设备编号",
            "fault_level": "故障等级",
        }
        lines = []
        for k, v in data.items():
            label = labels.get(k, k)
            lines.append(f"  · {label}: {v}")
        return "\n".join(lines)

    # ── 字段提取 ─────────────────────────────────────────

    @staticmethod
    def _extract_fields(text: str) -> dict:
        """从用户输入中提取各字段信息"""
        fields = {}

        # 设备名称
        eq_match = re.search(
            r"([\w\-]+(?:机床|车床|铣床|钻床|磨床|泵|阀|缸|电机|风机|压缩机|"
            r"机器人|输送带|变频器|变压器|PLC|触摸屏|焊机|机器人|机械臂)"
            r"|(?:机床|车床|铣床|钻床|磨床))",
            text,
        )
        if eq_match:
            fields["equipment_name"] = eq_match.group(1)

        # 位置
        loc_match = re.search(
            r"((?:[一二三四五]|1|2|3|4|5)号?(?:车间|厂房|产线|楼|区|工位)"
            r"|[\w]+车间|[\w]+产线|[\w]+工位)",
            text,
        )
        if loc_match:
            fields["location"] = loc_match.group()

        # 报修人
        name_match = re.search(r"(?:我叫|我是|报修人[：:]\s*)([一-龥]{2,4})", text)
        if name_match:
            fields["reporter"] = name_match.group(1)

        # 故障等级
        level_match = re.search(r"(紧急|高|中|低)", text)
        if level_match:
            fields["fault_level"] = level_match.group(1)

        # 故障描述 — 较长的描述文本
        desc_match = re.search(r"(.{8,}(?:故障|异常|报警|异响|漏[油气]|不\w+|卡\w+|损坏|冒烟))", text)
        if desc_match:
            fields["fault_description"] = desc_match.group(1)
        elif len(text) > 6 and "equipment_name" not in fields:
            fields["fault_description"] = text

        return fields

    # ── 持久化 ───────────────────────────────────────────

    def _get_db(self) -> sqlite3.Connection:
        if self._db_conn is None:
            config.DB_DIR.mkdir(parents=True, exist_ok=True)
            self._db_conn = sqlite3.connect(str(config.DB_PATH))
            self._db_conn.execute("""
                CREATE TABLE IF NOT EXISTS repair_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket_id TEXT UNIQUE,
                    equipment_name TEXT,
                    equipment_number TEXT,
                    fault_description TEXT,
                    location TEXT,
                    reporter TEXT,
                    contact TEXT,
                    fault_level TEXT,
                    status TEXT DEFAULT '已提交',
                    created_at TIMESTAMP,
                    updated_at TIMESTAMP
                )
            """)
            self._db_conn.commit()
        return self._db_conn

    def _save_repair_record(self, state: DialogueState) -> dict:
        ticket_id = f"REP-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        now = datetime.now()
        data = state.collected
        record = dict(data, ticket_id=ticket_id, status="已提交", created_at=now, updated_at=now)

        conn = self._get_db()
        conn.execute(
            """INSERT INTO repair_records
               (ticket_id, equipment_name, equipment_number, fault_description,
                location, reporter, contact, fault_level, status, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                ticket_id,
                data.get("equipment_name", ""),
                data.get("equipment_number", ""),
                data.get("fault_description", ""),
                data.get("location", ""),
                data.get("reporter", ""),
                data.get("contact", ""),
                data.get("fault_level", ""),
                "已提交",
                now,
                now,
            ),
        )
        conn.commit()
        return record

    # ── 工具 ─────────────────────────────────────────────

    @staticmethod
    def _build_response(state: DialogueState, message: str, *,
                        is_question: bool = False,
                        route_to_rag: bool = False) -> dict:
        if not route_to_rag:
            state.add_turn("", message)
        return {
            "session_id": state.session_id,
            "state": state.state,
            "message": message,
            "is_question": is_question,
            "route_to_rag": route_to_rag,
            "collected": dict(state.collected),
            "missing_fields": list(state.missing_fields),
            "history": state.to_dict()["history"],
        }
