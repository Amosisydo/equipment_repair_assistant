"""
意图识别与路由模块
- 对用户输入进行意图分类
- 提取关键实体信息
- 根据意图路由到对应处理模块
"""

import json
import re
from typing import Optional

import config

_INTENT_EXAMPLES = """用户输入: 我的机床主轴过热报警了
意图: report_fault

用户输入: 我想报修一台设备
意图: report_fault

用户输入: 上次报修怎么样了
意图: query_status

用户输入: 查询维修进度
意图: query_status

用户输入: 液压油温过高怎么办
意图: ask_knowledge

用户输入: 变频器报OC故障是什么原因
意图: ask_knowledge

用户输入: 你好
意图: greeting

用户输入: 帮我查一下车床参数
意图: ask_knowledge

用户输入: 三号空压机异响
意图: report_fault

用户输入: 今天天气不错
意图: other"""


def _build_intent_prompt(user_input: str, history: Optional[list] = None) -> str:
    history_text = ""
    if history:
        recent = [f"用户: {h.get('user', '')}\n助手: {h.get('bot', '')}"
                  for h in history[-3:]]
        history_text = "历史对话:\n" + "\n".join(recent) + "\n\n"

    return f"""{history_text}你是一个工业设备维修助手的意图识别模块。
请将用户的输入分类到以下意图之一：
- report_fault — 用户要报修故障、描述设备异常
- query_status — 用户查询报修进度
- ask_knowledge — 用户咨询设备故障原因/排查方法
- greeting — 问候
- other — 其他

参考示例：
{_INTENT_EXAMPLES}

用户当前输入: {user_input}

请只输出一个JSON，不要多余内容：
{{"intent": "意图标签", "confidence": 0.0~1.0, "entities": {{"equipment_name": "", "fault_description": "", "location": "", "reporter": ""}}, "reason": "简短判断理由"}}"""


class IntentRouter:
    """意图识别与路由"""

    def __init__(self, llm_client=None):
        self._llm = llm_client
        self._intent_patterns = {
            "ask_knowledge": [        # 优先匹配 — 咨询类关键词
                (r"原因|怎么办|怎么处理|排查|解决方法|如何.*解决|是什么.*问题|"
                 r"检查.*步骤|分析.*原因|常见故障|怎么.*修|什么.*导致", 15),
            ],
            "query_status": [
                (r"(查询|查一下|看看).*(进度|状态|怎么样|如何)", 12),
                (r"(报修|维修).*(进度|状态|怎么样|如何|到哪)", 12),
                (r"(修好|处理|搞定).*(没有|没|吗)", 12),
                (r"工程师.*来", 10),
            ],
            "report_fault": [
                (r"报修", 10),
                (r"故障|异常|报警|坏了|不行了|出事了|损坏", 8),
                (r"不[转动走良跑好行]", 8),
                (r"异响|漏[油气水电]|跳闸|过热|冒烟|死机|卡[住顿]", 8),
                (r"停机|熔断|烧坏|烧毁", 8),
            ],
            "greeting": [
                (r"^(你好|您好|早上好|下午好|晚上好|嗨|hi|hello)\b", 5),
            ],
        }

    def set_llm(self, llm_client):
        self._llm = llm_client

    def classify(self, user_input: str, history: Optional[list] = None) -> dict:
        """对用户输入进行意图分类，返回结构化结果"""
        # 1. 尝试 LLM 分类
        if self._llm:
            result = self._classify_with_llm(user_input, history)
            if result and result.get("intent"):
                return result

        # 2. LLM 不可用或失败时使用规则匹配
        return self._classify_with_rules(user_input)

    def _classify_with_llm(self, user_input: str, history: Optional[list] = None) -> dict:
        try:
            prompt = _build_intent_prompt(user_input, history)
            response = self._llm.invoke(prompt)
            text = response.content if hasattr(response, "content") else str(response)
            text = text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1] if "\n" in text else text
                text = text.rsplit("```", 1)[0]
            return json.loads(text)
        except Exception:
            return {}

    def _classify_with_rules(self, user_input: str) -> dict:
        entities = self._extract_entities(user_input)
        text = user_input.lower()

        scores = {}  # intent -> (total_score, matched_patterns)

        for intent, patterns in self._intent_patterns.items():
            total = 0
            matches = []
            for pat, weight in patterns:
                if re.search(pat, text) or re.search(pat, user_input):
                    total += weight
                    matches.append(pat)
            if total > 0:
                scores[intent] = (total, matches)

        if scores:
            best = max(scores.items(), key=lambda x: x[1][0])
            intent, (score, matched) = best
            reason = f"规则评分 {score}: {matched[0][:30]}"
            confidence = min(0.5 + score / 30, 0.95)
            return {"intent": intent, "confidence": round(confidence, 2),
                    "entities": entities, "reason": reason}

        return {
            "intent": "other", "confidence": 0.5,
            "entities": entities, "reason": "未匹配到规则，归为其他",
        }

    def _extract_entities(self, text: str) -> dict:
        entities = {
            "equipment_name": "",
            "fault_description": "",
            "location": "",
            "reporter": "",
        }

        # 提取设备名称 — 常见设备关键词
        equip_patterns = [
            r"(数控|CNC|加工中心)[\w]*(机床|中心)?",
            r"[稳压|液压|气动|伺服|变频](泵|站|系统|电机)?",
            r"[\w]*[机|床|泵|阀|缸|柜]",
            r"机器人",
            r"输送[带|线]",
            r"(空压|冷却|除尘|干燥)(机|器|系统)?",
        ]
        for pat in equip_patterns:
            m = re.search(pat, text)
            if m:
                entities["equipment_name"] = m.group()
                break

        # 尝试提取位置
        loc_match = re.search(r"([一二三]号?)?(车间|产线|工位|厂房|楼|区)", text)
        if loc_match:
            entities["location"] = loc_match.group()

        # 提取故障描述 — "XX故障/异常/问题" 前后的文本
        fault_match = re.search(r"(.{2,20}?)(故障|异常|报警|坏了|不[动转走良好]|异响|漏[油气]|跳闸|冒烟|死机|卡[住顿]|停机)", text)
        if fault_match:
            entities["fault_description"] = fault_match.group()

        return entities

    def route(self, intent: str) -> str:
        """返回处理该意图的目标模块名称"""
        routing = {
            "report_fault": "dialogue_manager",
            "query_status": "rag_engine",
            "ask_knowledge": "rag_engine",
            "greeting": "dialogue_manager",
            "other": "dialogue_manager",
        }
        return routing.get(intent, "dialogue_manager")
