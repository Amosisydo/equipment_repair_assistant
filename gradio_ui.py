"""
设备故障报修智能引导助手 — Gradio 前端界面
提供可视化对话交互、报修单填写引导、知识库查询等功能
"""

import json
import uuid
import requests
import gradio as gr

import config

API_BASE = f"http://{config.FLASK_HOST}:{config.FLASK_PORT}"


def _get_session_id():
    """从 localStorage 风格获取/创建 session_id"""
    return str(uuid.uuid4())[:8]


def chat_response(message: str, history, session_state):
    """Gradio 聊天回调"""
    if session_state is None:
        session_state = {"session_id": _get_session_id(), "expecting_input": True}
        session_state["session_id"] = _get_session_id()

    if not message.strip():
        return "", history, session_state

    session_id = session_state["session_id"]

    # 调用 Flask API
    try:
        resp = requests.post(
            f"{API_BASE}/api/chat",
            json={"session_id": session_id, "message": message},
            timeout=30,
        )
        if resp.status_code != 200:
            return "", history + [(message, f"服务异常 (HTTP {resp.status_code})")], session_state

        data = resp.json()
        bot_reply = data.get("message", "抱歉，我没有理解您的意思。")

        # 如果有缺失字段提示 — 在界面上额外提示进度
        missing = data.get("missing_fields", [])
        collected = data.get("collected", {})
        if missing and data.get("is_question"):
            progress = _build_progress_bar(collected, missing)
            bot_reply = progress + "\n\n" + bot_reply

        history = history + [(message, bot_reply)]

    except requests.exceptions.ConnectionError:
        history = history + [(message, "❌ 无法连接到后端服务，请确认 Flask 服务已启动。")]
    except Exception as e:
        history = history + [(message, f"❌ 发生错误: {str(e)}")]

    return "", history, session_state


def _build_progress_bar(collected: dict, missing: list) -> str:
    """生成字段收集进度条"""
    all_fields = config.REQUIRED_FAULT_FIELDS + config.OPTIONAL_FAULT_FIELDS[:2]
    done_count = sum(1 for f in all_fields if f in collected)
    total = len(all_fields)
    pct = int(done_count / total * 100) if total else 0

    filled = "█" * (pct // 10)
    empty = "░" * (10 - len(filled))
    progress = f"{filled}{empty} {done_count}/{total}"

    labels = {
        "equipment_name": "设备名称", "fault_description": "故障描述",
        "location": "所在位置", "reporter": "报修人",
        "contact": "联系方式", "equipment_number": "设备编号",
    }
    need = [labels.get(f, f) for f in missing[:3]]
    hint = " → ".join(need) if need else ""

    return f"报修进度: {progress} \n当前需填写: {hint}"


def reset_session(session_state):
    """重置会话"""
    if session_state and session_state.get("session_id"):
        try:
            requests.post(
                f"{API_BASE}/api/reset",
                json={"session_id": session_state["session_id"]},
                timeout=5,
            )
        except Exception:
            pass
    return [], {"session_id": _get_session_id(), "expecting_input": True}


def index_knowledge():
    """重建知识库索引"""
    try:
        resp = requests.post(f"{API_BASE}/api/index", json={"force": True}, timeout=60)
        data = resp.json()
        return data.get("message", "索引已重建")
    except Exception as e:
        return f"索引重建失败: {e}"


def check_status():
    """查看系统状态"""
    try:
        resp = requests.get(f"{API_BASE}/api/status", timeout=5)
        data = resp.json()
        return (
            f"RAG 知识库: {'就绪' if data.get('rag_ready') else '未初始化'} "
            f"({data.get('rag_docs', 0)} 个文档)\n"
            f"LLM 客户端: {'已配置' if data.get('llm_configured') else '未配置（使用规则模式）'}\n"
            f"当前会话数: {data.get('active_sessions', 0)}"
        )
    except Exception as e:
        return f"无法获取状态: {e}"


# ── 构建界面 ─────────────────────────────────────────────


CSS = """
#chat-col { height: 100vh; }
#info-col { height: 100vh; overflow-y: auto; }
.important-box { background: #fff3cd; border: 1px solid #ffc107; border-radius: 8px; padding: 12px; margin: 8px 0; }
"""

with gr.Blocks(title="设备故障报修智能助手", css=CSS, theme=gr.themes.Soft()) as demo:
    session_state = gr.State({"session_id": _get_session_id(), "expecting_input": True})

    gr.Markdown(
        "# 🏭 设备故障报修智能引导助手\n"
        "基于 RAG + 意图路由 + 多轮对话，实现报修流程自动化与规范化。"
    )

    with gr.Row(equal_height=False):
        # ── 左列: 聊天界面 ──
        with gr.Column(scale=3, elem_id="chat-col"):
            chatbot = gr.Chatbot(
                label="对话",
                height=520,
                bubble_full_width=False,
                render_markdown=True,
                value=[
                    (
                        None,
                        "您好！我是设备故障报修助手。您可以：\n\n"
                        "1. **报修故障** — 如「三号车床主轴过热」\n"
                        "2. **查询进度** — 如「查一下报修进度」\n"
                        "3. **咨询知识** — 如「液压油温过高怎么办」",
                    )
                ],
            )
            with gr.Row():
                msg = gr.Textbox(
                    label="输入消息",
                    placeholder="请输入设备故障描述或问题...",
                    scale=9,
                    container=False,
                )
                send_btn = gr.Button("发送", scale=1, variant="primary")
            with gr.Row():
                reset_btn = gr.Button("🔄 重置对话")
                status_btn = gr.Button("📊 系统状态")
                index_btn = gr.Button("📚 重建索引")

        # ── 右列: 信息面板 ──
        with gr.Column(scale=1, elem_id="info-col"):
            gr.Markdown("### 📋 快速报修入口")
            with gr.Row():
                quick_cnc = gr.Button("数控机床故障")
                quick_hyd = gr.Button("液压系统故障")
                quick_ele = gr.Button("电气系统故障")

            gr.Markdown("### 📖 使用说明")
            gr.Markdown(
                "**报修流程**\n"
                "1. 直接描述故障（如「车床主轴过热」）\n"
                "2. 按引导逐步填写设备名称、故障描述、位置、报修人\n"
                "3. 确认信息后提交，自动生成报修单\n\n"
                "**故障咨询**\n"
                "直接问原因或排查方法（如「变频器OC故障原因」）\n\n"
                "**注意事项**\n"
                "维修前务必断电/断气/上锁挂牌 (LOTO)"
            )

            status_display = gr.Textbox(label="系统信息", interactive=False, lines=4)

    # ── 事件绑定 ──

    def respond(message, history, state):
        return chat_response(message, history, state)

    send_evt = msg.submit(respond, [msg, chatbot, session_state], [msg, chatbot, session_state])
    send_btn.click(respond, [msg, chatbot, session_state], [msg, chatbot, session_state])

    reset_btn.click(reset_session, session_state, [chatbot, session_state])

    status_btn.click(check_status, None, status_display)
    index_btn.click(index_knowledge, None, status_display)

    # 快捷入口
    def quick_fault(template: str):
        def fn(state):
            sid = state["session_id"]
            return template, None, state
        return fn

    for btn, tmpl in [
        (quick_cnc, "数控机床出现加工精度超差"),
        (quick_hyd, "液压系统油温过高报警"),
        (quick_ele, "断路器跳闸，合不上"),
    ]:
        btn.click(quick_fault(tmpl), session_state, [msg, chatbot, session_state]).then(
            respond, [msg, chatbot, session_state], [msg, chatbot, session_state]
        )

# ── 启动 ─────────────────────────────────────────────────


def main():
    print(f"启动 Gradio 界面...")
    print(f"请确保 Flask 后端已在 {API_BASE} 运行")
    print(f"在浏览器中打开即可使用")
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)


if __name__ == "__main__":
    main()
