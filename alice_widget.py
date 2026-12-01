import base64
import os
import threading
import tkinter as tk
from io import BytesIO
from tkinter import scrolledtext, ttk

import requests
from PIL import Image, ImageGrab

from agent_core import build_chat_content, select_chat_model
from services.omni_service import call_omni


MAX_SCREEN_DIMENSION = 1600
MAX_SCREENSHOT_BYTES = 5 * 1024 * 1024
MAX_HISTORY_MESSAGES = 10
MODEL_NAME = (
    os.getenv("GEMINI_WIDGET_MODEL")
    or os.getenv("OMNI_WIDGET_MODEL")
    or "auto"
)
VISION_MODEL = (
    os.getenv("GEMINI_VISION_MODEL")
    or os.getenv("OMNI_VISION_MODEL")
    or ""
)


def screenshot_data_url(screenshot):
    image = screenshot.convert("RGB")
    image.thumbnail(
        (MAX_SCREEN_DIMENSION, MAX_SCREEN_DIMENSION),
        Image.Resampling.LANCZOS,
    )

    for _ in range(4):
        for quality in (85, 75, 65):
            output = BytesIO()
            image.save(output, format="JPEG", quality=quality, optimize=True)
            image_bytes = output.getvalue()
            if len(image_bytes) <= MAX_SCREENSHOT_BYTES:
                encoded = base64.b64encode(image_bytes).decode("ascii")
                return f"data:image/jpeg;base64,{encoded}"
        image.thumbnail(
            (max(1, int(image.width * 0.75)), max(1, int(image.height * 0.75))),
            Image.Resampling.LANCZOS,
        )

    raise ValueError("Não foi possível reduzir a captura para o limite de envio.")


def build_widget_messages(history, prompt, image_url):
    messages = [
        {"role": message["role"], "content": message["content"]}
        for message in history[-MAX_HISTORY_MESSAGES:]
    ]
    messages.append({
        "role": "user",
        "content": build_chat_content(prompt, [image_url]),
    })
    return messages


class AliceFloatingWidget:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("AlisMind - Assistente de tela")
        self.root.geometry("440x390")
        self.root.minsize(350, 280)
        self.root.attributes("-topmost", True)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.messages = []
        self.closing = False
        self._build_ui()

    def _build_ui(self):
        top_frame = ttk.Frame(self.root, padding=10)
        top_frame.pack(fill=tk.X)

        ttk.Label(
            top_frame,
            text="Pergunte sobre o que aparece na tela:",
        ).pack(anchor=tk.W)
        self.entry_query = ttk.Entry(top_frame)
        self.entry_query.pack(fill=tk.X, pady=(4, 8))
        self.entry_query.bind("<Return>", self.start_analysis_thread)

        self.btn_action = ttk.Button(
            top_frame,
            text="Capturar tela e analisar",
            command=self.start_analysis_thread,
        )
        self.btn_action.pack(fill=tk.X)

        self.lbl_status = ttk.Label(
            top_frame,
            text=(
                "A tela inteira será enviada ao Gemini (Google AI Studio) somente "
                "quando você pedir. A captura não é salva em arquivo."
            ),
            wraplength=410,
        )
        self.lbl_status.pack(anchor=tk.W, pady=(6, 0))

        response_frame = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        response_frame.pack(fill=tk.BOTH, expand=True)
        ttk.Label(response_frame, text="Conversa").pack(anchor=tk.W)
        self.text_response = scrolledtext.ScrolledText(
            response_frame,
            wrap=tk.WORD,
            state=tk.DISABLED,
            font=("Segoe UI", 9),
        )
        self.text_response.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

    def start_analysis_thread(self, _event=None):
        prompt = self.entry_query.get().strip()
        if not prompt:
            self.lbl_status.configure(text="Escreva uma pergunta antes de capturar.")
            return

        self.btn_action.configure(state=tk.DISABLED)
        self.lbl_status.configure(text="Ocultando o widget para capturar a tela...")
        self.root.withdraw()
        self.root.after(350, self._capture_and_start_request, prompt)

    def _capture_and_start_request(self, prompt):
        try:
            screenshot = ImageGrab.grab()
            try:
                image_url = screenshot_data_url(screenshot)
            finally:
                screenshot.close()
        except (OSError, ValueError) as error:
            self.root.deiconify()
            self._show_error(f"Não foi possível capturar a tela: {error}")
            return

        self.root.deiconify()
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.lbl_status.configure(text="Tela capturada. Consultando o modelo...")
        threading.Thread(
            target=self._run_inference,
            args=(prompt, image_url),
            daemon=True,
        ).start()

    def _run_inference(self, prompt, image_url):
        history = self.messages[-MAX_HISTORY_MESSAGES:]
        messages = build_widget_messages(history, prompt, image_url)
        model_name = select_chat_model(MODEL_NAME, VISION_MODEL, True)
        try:
            response = call_omni(
                messages,
                model_name=model_name,
                temperature=0.5,
                max_tokens=1500,
            )
        except (requests.RequestException, ValueError, KeyError, OSError) as error:
            self._schedule_ui_update(
                self._show_error,
                f"Não foi possível concluir a análise: {error}",
            )
            return

        self._schedule_ui_update(self._show_response, prompt, response)

    def _schedule_ui_update(self, callback, *args):
        if self.closing:
            return
        try:
            self.root.after(0, callback, *args)
        except tk.TclError:
            return

    def _show_response(self, prompt, response):
        self.messages.extend([
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ])
        self.messages = self.messages[-MAX_HISTORY_MESSAGES:]
        self.text_response.configure(state=tk.NORMAL)
        self.text_response.delete("1.0", tk.END)
        for message in self.messages:
            speaker = "Você" if message["role"] == "user" else "AlisMind"
            self.text_response.insert(
                tk.END,
                f"{speaker}:\n{message['content']}\n\n",
            )
        self.text_response.configure(state=tk.DISABLED)
        self.lbl_status.configure(text="Resposta recebida.")
        self.btn_action.configure(state=tk.NORMAL)
        self.entry_query.focus_set()

    def _show_error(self, error_message):
        self.lbl_status.configure(text=error_message)
        self.btn_action.configure(state=tk.NORMAL)

    def close(self):
        self.closing = True
        self.root.destroy()

    def run(self):
        self.root.mainloop()


AlisFloatingWidget = AliceFloatingWidget


def main():
    AliceFloatingWidget().run()


if __name__ == "__main__":
    main()