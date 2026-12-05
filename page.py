# app.py
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
# 本地调试用根目录 .env；服务器由 systemd EnvironmentFile 注入，override=False 不覆盖
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=False)
import gradio as gr
from hybrid_wealth_advisor_langgraph import run_wealth_advisor, build_customer_profile

MODE_LABEL = {
    "reactive": "⚡ 反应式（快速响应）",
    "deliberative": "🧠 深思熟虑（深度分析）"
}

# 全局保存用户配置
user_profile = {}

def save_profile(risk, horizon, total_value, stock, bond, cash, alt, goals, prefs):
    """保存用户资产配置（带比例校验）"""
    global user_profile
    
    total_pct = stock + bond + cash + alt
    
    # 校验：不能全为0
    if total_pct <= 0:
        return "⚠️ 比例总和不能为0，请填写至少一项资产配置"
    
    # 校验：是否等于100%
    diff = round(total_pct - 100, 2)
    warning = ""
    if abs(diff) > 0.01:
        warning = f"⚠️ 您填写的比例总和为 {total_pct}%，已自动按比例归一化为100%\n"
    
    # 归一化
    user_profile = build_customer_profile(
        risk_tolerance=risk,
        investment_horizon=horizon,
        portfolio_value=float(total_value),
        stock_pct=round(stock / total_pct, 4),
        bond_pct=round(bond / total_pct, 4),
        cash_pct=round(cash / total_pct, 4),
        alt_pct=round(alt / total_pct, 4),
        goals=goals,
        preferences=prefs
    )
    
    alloc = user_profile["current_allocations"]
    return (f"{warning}"
            f"✅ 配置已保存！\n"
            f"风险偏好: {risk} | 期限: {horizon} | 总资产: ¥{float(total_value):,.0f}\n"
            f"实际配置比例: 股票 {alloc['股票']*100:.1f}% | 债券 {alloc['债券']*100:.1f}% | "
            f"现金 {alloc['现金']*100:.1f}% | 另类 {alloc['另类投资']*100:.1f}%\n"
            f"目标: {goals} | 偏好: {prefs}")

def chat_with_advisor(message, history, risk, horizon, total_value, stock, bond, cash, alt, goals, prefs):
    """对话函数，自动使用用户保存的配置"""
    global user_profile
    
    # 如果没有保存过配置，先用当前面板值构建
    if not user_profile:
        total = stock + bond + cash + alt
        if total <= 0:
            return "⚠️ 请先点击「保存配置」录入您的资产信息"
        profile = build_customer_profile(
            risk_tolerance=risk,
            investment_horizon=horizon,
            portfolio_value=float(total_value),
            stock_pct=round(stock / total, 4),
            bond_pct=round(bond / total, 4),
            cash_pct=round(cash / total, 4),
            alt_pct=round(alt / total, 4),
            goals=goals,
            preferences=prefs
        )
    else:
        profile = user_profile
    
    try:
        result = run_wealth_advisor(message, custom_profile=profile)
        mode = result.get("processing_mode", "reactive")
        ans = result.get("final_response", "（无响应）")
        header = f"**{MODE_LABEL.get(mode, mode)}**\n\n"
        return header + ans
    except Exception as e:
        return f"⚠️ 运行出错: {e}\n（若 429 限流，请等待 60 秒后重试）"

EXAMPLES = [
    "今天上证指数的表现如何？",
    "我的投资组合中股票占比是多少？",
    "根据当前市场情况，我应该如何调整投资组合？",
    "我想为子女准备教育金，请帮我设计一个10年期的投资计划。"
]

with gr.Blocks(title="混合式投顾助手 · LangGraph + Qwen-Plus") as demo:
    gr.Markdown(
        "## 🏦 混合式财富管理投顾助手\n"
        "基于 LangGraph + 通义千问 **qwen-plus** + **实时上证行情**\n\n"
        "> 💡 请先在下方录入您的资产配置，再开始对话"
    )
    
    # ===== 资产配置录入面板 =====
    with gr.Accordion("📊 我的资产配置（点击展开/收起）", open=True):
        with gr.Row():
            risk = gr.Radio(["保守型", "稳健型", "平衡型", "成长型", "进取型"], value="平衡型", label="风险承受能力")
            horizon = gr.Radio(["短期", "中期", "长期"], value="中期", label="投资期限")
        with gr.Row():
            total_value = gr.Number(value=1000000, label="投资组合总价值（元）", minimum=0)
        with gr.Row():
            stock = gr.Number(value=40, label="股票占比（%）", minimum=0, maximum=100)
            bond = gr.Number(value=30, label="债券占比（%）", minimum=0, maximum=100)
            cash = gr.Number(value=10, label="现金占比（%）", minimum=0, maximum=100)
            alt = gr.Number(value=20, label="另类投资占比（%）", minimum=0, maximum=100)
        with gr.Row():
            goals = gr.Textbox(value="资产稳健增值, 子女教育金", label="财务目标（逗号分隔）")
            prefs = gr.Textbox(value="宽基指数, ESG投资", label="投资偏好（逗号分隔）")
        save_btn = gr.Button("💾 保存配置", variant="primary")
        profile_status = gr.Textbox(label="配置状态", interactive=False)
        save_btn.click(
            save_profile,
            inputs=[risk, horizon, total_value, stock, bond, cash, alt, goals, prefs],
            outputs=profile_status
        )
    
    gr.Markdown("---")
    
    # ===== 对话区域 =====
    chatbot = gr.Chatbot(height=450, type="messages")
    msg = gr.Textbox(placeholder="输入投顾问题，回车发送…", show_label=False)
    with gr.Row():
        send = gr.Button("发送", variant="primary")
        clear = gr.Button("清空对话")
    
    # 收集所有输入
    all_inputs = [msg, chatbot, risk, horizon, total_value, stock, bond, cash, alt, goals, prefs]
    
    def user_send(message, history, *args):
        if not message.strip(): return "", history
        history = history or []
        history.append({"role": "user", "content": message})
        reply = chat_with_advisor(message, history, *args)
        history.append({"role": "assistant", "content": reply})
        return "", history
    
    msg.submit(user_send, inputs=all_inputs, outputs=[msg, chatbot])
    send.click(user_send, inputs=all_inputs, outputs=[msg, chatbot])
    clear.click(lambda: ([], ""), None, [chatbot, msg])
    
    gr.Examples(examples=EXAMPLES, inputs=msg)

if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    demo.launch(server_name="0.0.0.0", server_port=port, auth=("admin", "Chen716145"), share=False)
