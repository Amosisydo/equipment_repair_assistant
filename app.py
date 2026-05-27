"""
设备故障报修智能引导助手 — Flask 后端
提供 REST API 供 Gradio 前端或其他客户端调用
"""

import json
import logging
import os
from typing import Optional

from flask import Flask, request, jsonify
from flask_cors import CORS

from config import FLASK_HOST, FLASK_PORT, FLASK_DEBUG, INTENT_LABELS, LLM_TEMPERATURE
from modules.intent_router import IntentRouter
from modules.rag_engine import RAGEngine
from modules.dialogue_manager import DialogueManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("equip-repair")

app = Flask(__name__)
CORS(app)

# ── 全局组件 ────────────────────────────────────────────

intent_router = IntentRouter()
rag_engine = RAGEngine()
dialogue_manager = DialogueManager()
_llm_client: Optional[object] = None


def init_llm():
    """初始化 LLM 客户端（支持 OpenAI 和 Ollama）；
       无有效 API Key 时自动跳过，使用规则模式"""
    global _llm_client
    try:
        from config import LLM_PROVIDER

        if LLM_PROVIDER == "openai":
            from config import LLM_API_KEY
            if not LLM_API_KEY or LLM_API_KEY.startswith("sk-placeholder"):
                logger.info("LLM: 未设置有效 OpenAI API Key，跳过")
                return
            from langchain_openai import ChatOpenAI
            from config import LLM_API_BASE, LLM_MODEL
            _llm_client = ChatOpenAI(
                api_key=LLM_API_KEY,
                base_url=LLM_API_BASE,
                model=LLM_MODEL,
                temperature=LLM_TEMPERATURE,
                timeout=30,
            )
            logger.info(f"LLM: OpenAI ({LLM_MODEL})")
        elif LLM_PROVIDER == "ollama":
            from langchain_ollama import ChatOllama
            from config import OLLAMA_BASE_URL, OLLAMA_MODEL
            _llm_client = ChatOllama(
                base_url=OLLAMA_BASE_URL,
                model=OLLAMA_MODEL,
                temperature=LLM_TEMPERATURE,
            )
            logger.info(f"LLM: Ollama ({OLLAMA_MODEL})")
        else:
            logger.info("LLM: 未配置 (LLM_PROVIDER=%s)，使用规则模式", LLM_PROVIDER)
            return

        intent_router.set_llm(_llm_client)
        rag_engine.set_llm(_llm_client)

    except ImportError as e:
        logger.warning("LLM 依赖未安装，将使用规则模式: %s", e)
    except Exception as e:
        logger.warning("LLM 初始化失败，将使用规则模式: %s", e)


# ── API 路由 ─────────────────────────────────────────────


@app.route("/api/chat", methods=["POST"])
def chat():
    """核心对话接口"""
    data = request.get_json(force=True, silent=True) or {}
    session_id = data.get("session_id", "")
    user_input = (data.get("message") or "").strip()

    if not user_input:
        return jsonify({"error": "消息不能为空"}), 400

    # 1. 意图识别
    intent_result = intent_router.classify(user_input)
    intent = intent_result.get("intent", "other")
    entities = intent_result.get("entities", {})

    logger.info("[%s] intent=%s | input=%s", session_id[:8], intent, user_input[:50])

    # 2. 确认阶段特殊处理
    state = dialogue_manager.get_session(session_id)
    if state and state.state == "confirming":
        result = dialogue_manager.handle_confirmation(session_id, user_input)
        return jsonify({
            "session_id": session_id,
            "intent": intent,
            "intent_label": INTENT_LABELS.get(intent, "其他"),
            **result,
        })

    # 3. 对话管理处理
    result = dialogue_manager.process(session_id, user_input, intent, entities)

    # 4. 如果需要 RAG 查询
    if result.get("route_to_rag"):
        if intent == "ask_knowledge":
            rag_result = rag_engine.query(user_input)
            message = rag_result.get("answer", "")
        elif intent == "query_status":
            message = rag_engine.query_repair_status(user_input)
        else:
            message = result.get("message", "")

        result["message"] = message
        result["route_to_rag"] = False

        # 记录到对话历史
        if state:
            state.add_turn(user_input, message)
        else:
            state = dialogue_manager.get_or_create_session(session_id)
            state.add_turn(user_input, message)

    else:
        if state:
            state.add_turn(user_input, result.get("message", ""))

    # 5. 补充信息收集状态
    result["collected"] = dict(state.collected) if state else {}
    result["missing_fields"] = list(state.missing_fields) if state else []

    return jsonify({
        "session_id": session_id,
        "intent": intent,
        "intent_label": INTENT_LABELS.get(intent, "其他"),
        **result,
    })


@app.route("/api/reset", methods=["POST"])
def reset_session():
    """重置会话"""
    data = request.get_json(force=True, silent=True) or {}
    session_id = data.get("session_id", "")
    if session_id:
        # 重新创建新会话
        dialogue_manager.get_or_create_session(session_id)
        # 重置为新状态
        from modules.dialogue_manager import DialogueState
        dialogue_manager._sessions[session_id] = DialogueState(session_id)
        return jsonify({"status": "ok", "session_id": session_id})
    return jsonify({"error": "缺少 session_id"}), 400


@app.route("/api/index", methods=["POST"])
def build_index():
    """手动重建知识库索引"""
    force = request.get_json(force=True, silent=True) or {}
    msg = rag_engine.build_index(force_rebuild=force.get("force", False))
    return jsonify({"status": "ok", "message": msg})


@app.route("/api/status", methods=["GET"])
def status():
    """系统状态"""
    return jsonify({
        "rag_ready": rag_engine.is_ready,
        "rag_docs": rag_engine.docs_count,
        "active_sessions": len(dialogue_manager._sessions),
        "llm_configured": _llm_client is not None,
    })


# ── 启动 ─────────────────────────────────────────────────


def main():
    logger.info("=" * 50)
    logger.info("设备故障报修智能引导助手")
    logger.info("=" * 50)

    init_llm()

    # 构建知识库索引
    try:
        msg = rag_engine.build_index()
        logger.info("RAG: %s", msg)
    except Exception as e:
        logger.warning("RAG 索引构建失败 (可稍后通过 /api/index 重试): %s", e)

    logger.info("Flask 服务启动: http://%s:%d", FLASK_HOST, FLASK_PORT)
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)


if __name__ == "__main__":
    main()
