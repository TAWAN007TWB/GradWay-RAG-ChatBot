"""Run the chatbot: python app.py"""

import logging
import os

import gradio as gr
from openai import OpenAI

from gradway_rag.chatbot import AdmissionChatbot
from gradway_rag.config import Settings


def build_ui(bot: AdmissionChatbot) -> gr.Blocks:
    def respond(message: str, history: list | None):
        history = history or []
        if not message.strip():
            return "", history
        return "", history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": bot.answer(message)},
        ]

    with gr.Blocks(title="GradWay") as demo:
        gr.Markdown("# GradWay: Admission Chatbot")
        chat = gr.Chatbot()
        box = gr.Textbox(
            show_label=False,
            placeholder="เช่น มหาวิทยาลัยเชียงใหม่ คณะวิศวกรรมศาสตร์ รอบ 1 รับกี่คน?",
        )
        box.submit(respond, [box, chat], [box, chat])
        gr.Button("Clear").click(lambda: [], None, chat)
    return demo


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("กรุณาตั้งค่า OPENAI_API_KEY ก่อนใช้งาน")
    build_ui(AdmissionChatbot(OpenAI(), Settings.from_env())).launch()


if __name__ == "__main__":
    main()
