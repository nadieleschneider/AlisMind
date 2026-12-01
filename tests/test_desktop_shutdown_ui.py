import json
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

from agent_core import AgentStore


class DesktopShutdownUITests(unittest.TestCase):
    def setUp(self):
        self.api_key_patch = patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "test-gemini-api-key"},
        )
        self.api_key_patch.start()
        self.addCleanup(self.api_key_patch.stop)

    def test_empty_chat_offers_to_resume_a_recent_conversation(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        with tempfile.TemporaryDirectory() as directory:
            memory_dir = Path(directory) / "memory"
            memory_dir.mkdir()
            (memory_dir / "previous-chat.json").write_text(
                json.dumps(
                    {
                        "id": "previous-chat",
                        "titulo": "Planejando um projeto",
                        "data": "2026-11-07 10:00:00",
                        "mensagens": [
                            {"role": "user", "content": "Quero planejar meu projeto Python."},
                            {"role": "assistant", "content": "Vamos definir os passos."},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            os.environ["OMNI_MEMORY_DIR"] = str(memory_dir)
            st.cache_data.clear()
            try:
                with patch("socket.create_connection"):
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    next(
                        button
                        for button in app.button
                        if button.label == "Nova conversa"
                    ).click().run()

                    self.assertTrue(
                        any(
                            "Último assunto: Quero planejar meu projeto Python."
                            in element.value
                            for element in app.caption
                        )
                    )
                    next(
                        button
                        for button in app.button
                        if button.key == "resume_previous_chat"
                    ).click().run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertEqual(app.session_state["session_id"], "previous-chat")
                self.assertEqual(
                    app.session_state["messages"][0]["content"],
                    "Quero planejar meu projeto Python.",
                )
            finally:
                st.cache_data.clear()
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_chat_saves_memory_only_after_explicit_action(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        with tempfile.TemporaryDirectory() as directory:
            memory_dir = Path(directory) / "memory"
            os.environ["OMNI_MEMORY_DIR"] = str(memory_dir)
            st.cache_data.clear()
            try:
                with patch("socket.create_connection"):
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    app.text_area(key="chat_memory_content").set_value(
                        "Prefiro respostas com exemplos."
                    )
                    next(
                        button
                        for button in app.button
                        if button.key == "save_chat_memory"
                    ).click().run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                store = AgentStore(memory_dir / "omni_agent.sqlite3")
                self.assertEqual(
                    store.list_memories()[0]["content"],
                    "Prefiro respostas com exemplos.",
                )
            finally:
                st.cache_data.clear()
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_resume_advice_stays_in_chat_without_requesting_an_upload(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "candidates": [{
                "content": {"parts": [{"text": "Vamos conversar sobre isso."}]},
            }]
        }
        with tempfile.TemporaryDirectory() as directory:
            os.environ["OMNI_MEMORY_DIR"] = str(Path(directory) / "memory")
            try:
                with patch("services.omni_service._HTTP_SESSION.post", return_value=response) as post:
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    app.chat_input[0].set_value(
                        "Quero conversar sobre como melhorar meu currículo para "
                        "conseguir um estágio. Não quero enviar arquivo agora."
                    ).run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertEqual(post.call_count, 1)
                self.assertEqual(app.session_state["workspace_navigation"], "Chat principal")
                payload = post.call_args.kwargs["json"]
                messages = payload["contents"]
                system_prompt = "\n".join(
                    part["text"]
                    for part in payload["systemInstruction"]["parts"]
                )
                self.assertIn("não a redirecione automaticamente", system_prompt)
                self.assertIn("nem peça que envie ou carregue", system_prompt)
                self.assertEqual(messages[0]["role"], "user")
                self.assertEqual(
                    app.session_state["messages"][-1]["content"],
                    "Vamos conversar sobre isso.",
                )
            finally:
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_existing_resume_pdf_is_rebuilt_with_current_visual_layout(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        resume_text = (
            "**Candidate Example**\n"
            "Example City | (00) 00000-0000 | candidate@example.com\n"
            "LinkedIn: linkedin.com/in/example | GitHub: github.com/example\n\n"
            "## RESUMO PROFISSIONAL\n"
            "Experiência com Power\u2011BI e privacy\u2011by\u2011design."
        )
        with tempfile.TemporaryDirectory() as directory:
            os.environ["OMNI_MEMORY_DIR"] = str(Path(directory) / "memory")
            st.cache_data.clear()
            try:
                with patch("socket.create_connection"):
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    app.radio[0].set_value("Otimizador de currículo").run()
                    app.session_state["optimized_resume"] = resume_text
                    app.session_state["optimized_resume_pdf_visual"] = b"stale visual"
                    app.session_state["optimized_resume_pdf_ats"] = b"stale ats"
                    app.session_state["optimized_resume_pdf_layout_version"] = 2
                    app.run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertEqual(
                    app.session_state["optimized_resume_pdf_layout_version"],
                    3,
                )
                self.assertNotEqual(
                    app.session_state["optimized_resume_pdf_visual"],
                    b"stale visual",
                )
                self.assertNotEqual(
                    app.session_state["optimized_resume_pdf_ats"],
                    b"stale ats",
                )
                self.assertEqual(
                    app.session_state["optimized_resume"].count(
                        "candidate@example.com"
                    ),
                    1,
                )
            finally:
                st.cache_data.clear()
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_resume_optimizer_offers_three_output_languages(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        with tempfile.TemporaryDirectory() as directory:
            os.environ["OMNI_MEMORY_DIR"] = str(Path(directory) / "memory")
            st.cache_data.clear()
            try:
                with patch("socket.create_connection"):
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    app.radio[0].set_value("Otimizador de currículo").run()

                for idioma, rotulo in (
                    ("Português", "Gerar em português"),
                    ("Espanhol", "Gerar em espanhol"),
                    ("Inglês", "Gerar em inglês"),
                ):
                    botao_idioma = next(
                        button for button in app.button if button.label == rotulo
                    )
                    botao_idioma.click().run()
                    self.assertEqual(
                        app.session_state["ats_resume_language"],
                        idioma,
                    )

                self.assertTrue(
                    any(
                        "Carregue ou cole o currículo" in error.value
                        for error in app.error
                    )
                )
                self.assertFalse(app.exception, [e.message for e in app.exception])
            finally:
                st.cache_data.clear()
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_resume_fit_analysis_can_be_discussed_with_its_context(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        fit_response = Mock()
        fit_response.raise_for_status.return_value = None
        fit_response.json.return_value = {
            "candidates": [{
                "content": {
                    "parts": [{"text": (
                        "1. **Veredito:** Talvez\n"
                        "2. **Motivo:** O currículo demonstra experiência com Python, "
                        "mas não evidencia Django, requisito obrigatório da vaga.\n"
                        "3. **Dica Estratégica:** Destaque o projeto de automação "
                        "em Python."
                    )}],
                }
            }]
        }
        discussion_response = Mock()
        discussion_response.raise_for_status.return_value = None
        discussion_response.json.return_value = {
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": "Você pode destacar como aprendeu novas ferramentas."
                    }],
                }
            }]
        }
        with tempfile.TemporaryDirectory() as directory:
            os.environ["OMNI_MEMORY_DIR"] = str(Path(directory) / "memory")
            st.cache_data.clear()
            try:
                with patch(
                    "services.omni_service._HTTP_SESSION.post",
                    side_effect=[fit_response, discussion_response],
                ) as post:
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    app.radio(key="workspace_navigation").set_value(
                        "Otimizador de currículo"
                    ).run()
                    app.text_area(key="ats_resume_text").set_value(
                        "Experiência com Python em projeto de automação."
                    ).run()
                    app.text_area(key="ats_job_description").set_value(
                        "A vaga exige Python e Django."
                    ).run()
                    next(
                        button
                        for button in app.button
                        if button.label == "Analisar aderência à vaga"
                    ).click().run()

                    self.assertIn(
                        "job_fit_discussion_context",
                        app.session_state,
                    )
                    question_key = "job_fit_discussion_question_0"
                    app.text_area(key=question_key).set_value(
                        "Como posso explicar que ainda não conheço Django?"
                    ).run()
                    app.button(key="send_job_fit_discussion").click().run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertEqual(post.call_count, 2)
                payload = post.call_args_list[1].kwargs["json"]
                messages = payload["contents"]
                context_prompt = payload["systemInstruction"]["parts"][0]["text"]
                self.assertIn("ANÁLISE DE ADERÊNCIA:", context_prompt)
                self.assertIn("Experiência com Python", context_prompt)
                self.assertIn("A vaga exige Python e Django", context_prompt)
                self.assertEqual(
                    messages[-1]["parts"][0]["text"],
                    "Como posso explicar que ainda não conheço Django?",
                )
                self.assertEqual(
                    app.session_state["job_fit_discussion_messages"][-1]["content"],
                    "Você pode destacar como aprendeu novas ferramentas.",
                )
            finally:
                st.cache_data.clear()
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_sidebar_opens_screen_widget_with_api_settings_from_app(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        previous_api_key = os.environ.get("GEMINI_API_KEY")
        with tempfile.TemporaryDirectory() as directory:
            os.environ["OMNI_MEMORY_DIR"] = str(Path(directory) / "memory")
            os.environ["GEMINI_API_KEY"] = "test-widget-api-key"
            try:
                process = Mock()
                process.poll.return_value = None
                with patch("subprocess.Popen", return_value=process) as popen:
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    widget_button = next(
                        button
                        for button in app.button
                        if button.key == "open_screen_widget"
                    )
                    widget_button.click().run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                command = popen.call_args.args[0]
                environment = popen.call_args.kwargs["env"]
                self.assertEqual(command[-1], str(Path(__file__).resolve().parents[1] / "alice_widget.py"))
                self.assertEqual(environment["GEMINI_API_KEY"], "test-widget-api-key")
                self.assertEqual(environment["GEMINI_WIDGET_MODEL"], "auto")
                self.assertEqual(environment["GEMINI_VISION_MODEL"], "")
                self.assertNotIn("test-widget-api-key", " ".join(command))
            finally:
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir
                if previous_api_key is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = previous_api_key

    def test_chat_returns_a_friendly_message_without_long_connection_retries(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        with tempfile.TemporaryDirectory() as directory:
            os.environ["OMNI_MEMORY_DIR"] = str(Path(directory) / "memory")
            try:
                with (
                    patch(
                        "services.omni_service._HTTP_SESSION.post",
                        side_effect=requests.ConnectionError("connection refused"),
                    ) as post,
                ):
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    app.chat_input[0].set_value("Teste").run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertEqual(post.call_count, 1)
                self.assertEqual(
                    app.session_state["messages"][-1]["content"],
                    "⚠️ Não foi possível conectar à API oficial do Gemini. Verifique "
                    "sua conexão com a internet e tente novamente.",
                )
            finally:
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_chat_reports_temporary_model_overload_without_waiting(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        overloaded_response = Mock()
        overloaded_response.status_code = 429
        overloaded_response.raise_for_status.side_effect = requests.HTTPError(
            response=overloaded_response
        )
        with tempfile.TemporaryDirectory() as directory:
            os.environ["OMNI_MEMORY_DIR"] = str(Path(directory) / "memory")
            try:
                with (
                    patch(
                        "services.omni_service._HTTP_SESSION.post",
                        return_value=overloaded_response,
                    ) as post,
                ):
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    app.chat_input[0].set_value("Analise a imagem").run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertEqual(post.call_count, 1)
                self.assertIn("limite", app.session_state["messages"][-1]["content"])
            finally:
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_chat_shows_clear_connection_instructions_after_network_failure(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        with tempfile.TemporaryDirectory() as directory:
            os.environ["OMNI_MEMORY_DIR"] = str(Path(directory) / "memory")
            try:
                with (
                    patch(
                        "services.omni_service._HTTP_SESSION.post",
                        side_effect=requests.ConnectionError("connection refused"),
                    ) as post,
                ):
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    app.chat_input[0].set_value("Teste").run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertEqual(post.call_count, 1)
                self.assertIn(
                    "API oficial do Gemini",
                    app.session_state["messages"][-1]["content"],
                )
                self.assertNotIn(
                    "localhost:20128",
                    app.session_state["messages"][-1]["content"],
                )
            finally:
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_sidebar_connection_check_explains_when_service_is_offline(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        with tempfile.TemporaryDirectory() as directory:
            os.environ["OMNI_MEMORY_DIR"] = str(Path(directory) / "memory")
            try:
                with patch(
                    "services.omni_service.test_omni_connection",
                    return_value=False,
                ):
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    next(
                        button
                        for button in app.button
                        if button.key == "test_omni_connection"
                    ).click().run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertTrue(
                    any(
                        "Não foi possível validar" in element.value
                        for element in app.error
                    )
                )
            finally:
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_chat_can_be_pinned_and_stays_pinned_after_a_reply(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        with tempfile.TemporaryDirectory() as directory:
            memory_dir = Path(directory) / "memory"
            memory_dir.mkdir()
            pinned_chat = {
                "id": "pinned-chat",
                "titulo": "Conversa fixada",
                "data": "2026-10-30 10:00:00",
                "mensagens": [{"role": "user", "content": "Olá"}],
            }
            recent_chat = {
                "id": "recent-chat",
                "titulo": "Conversa recente",
                "data": "2026-10-31 10:00:00",
                "mensagens": [{"role": "user", "content": "Oi"}],
            }
            (memory_dir / "pinned-chat.json").write_text(
                json.dumps(pinned_chat),
                encoding="utf-8",
            )
            (memory_dir / "recent-chat.json").write_text(
                json.dumps(recent_chat),
                encoding="utf-8",
            )
            response = Mock()
            response.raise_for_status.return_value = None
            response.json.return_value = {
                "candidates": [{
                    "content": {"parts": [{"text": "Resposta"}]},
                }]
            }
            os.environ["OMNI_MEMORY_DIR"] = str(memory_dir)
            st.cache_data.clear()
            try:
                with (
                    patch("socket.create_connection"),
                    patch(
                        "services.omni_service._HTTP_SESSION.post",
                        return_value=response,
                    ),
                ):
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    next(
                        button
                        for button in app.button
                        if button.key == "fixar_sessao_pinned-chat"
                    ).click().run()
                    next(
                        button
                        for button in app.button
                        if button.key == "sessao_pinned-chat"
                    ).click().run()
                    app.chat_input[0].set_value("Mais uma mensagem").run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                persisted = json.loads(
                    (memory_dir / "pinned-chat.json").read_text(encoding="utf-8")
                )
                self.assertTrue(persisted["fixada"])
                self.assertEqual(persisted["mensagens"][-1]["content"], "Resposta")
                self.assertTrue(
                    any(
                        button.key == "sessao_pinned-chat"
                        and button.label.startswith("📌")
                        for button in app.button
                    )
                )
                self.assertLess(
                    [button.key for button in app.button].index("sessao_pinned-chat"),
                    [button.key for button in app.button].index("sessao_recent-chat"),
                )
            finally:
                st.cache_data.clear()
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_deleting_chat_requires_confirmation_and_selects_remaining_chat(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        with tempfile.TemporaryDirectory() as directory:
            memory_dir = Path(directory) / "memory"
            memory_dir.mkdir()
            for session_id, title, timestamp in (
                ("delete-chat", "Apagar esta", "2026-10-31 10:00:00"),
                ("keep-chat", "Manter esta", "2026-10-30 10:00:00"),
            ):
                (memory_dir / f"{session_id}.json").write_text(
                    json.dumps(
                        {
                            "id": session_id,
                            "titulo": title,
                            "data": timestamp,
                            "mensagens": [{"role": "user", "content": title}],
                        }
                    ),
                    encoding="utf-8",
                )
            os.environ["OMNI_MEMORY_DIR"] = str(memory_dir)
            st.cache_data.clear()
            try:
                with patch("socket.create_connection"):
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    next(
                        button
                        for button in app.button
                        if button.key == "apagar_sessao_delete-chat"
                    ).click().run()

                    self.assertTrue((memory_dir / "delete-chat.json").exists())
                    next(
                        checkbox
                        for checkbox in app.checkbox
                        if checkbox.key == "confirm_delete_chat_delete-chat"
                    ).set_value(True).run()
                    next(
                        button
                        for button in app.button
                        if button.key == "confirm_delete_chat_button_delete-chat"
                    ).click().run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertFalse((memory_dir / "delete-chat.json").exists())
                self.assertTrue((memory_dir / "keep-chat.json").exists())
                self.assertEqual(app.session_state["session_id"], "keep-chat")
                self.assertEqual(app.session_state["session_titulo"], "Manter esta")
            finally:
                st.cache_data.clear()
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_chat_retries_context_length_errors_with_recent_messages(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        error_response = requests.Response()
        error_response.status_code = 400
        error_response._content = json.dumps(
            {
                "error": {
                    "message": "Request payload size exceeds the maximum allowed.",
                    "type": "invalid_request_error",
                    "param": "messages",
                }
            }
        ).encode("utf-8")
        success_response = Mock()
        success_response.raise_for_status.return_value = None
        success_response.json.return_value = {
            "candidates": [{
                "content": {
                    "parts": [{"text": "Resposta após reduzir o contexto."}],
                },
            }]
        }

        with tempfile.TemporaryDirectory() as directory:
            os.environ["OMNI_MEMORY_DIR"] = str(Path(directory) / "memory")
            try:
                with (
                    patch(
                        "services.omni_service._HTTP_SESSION.post",
                        side_effect=[error_response, success_response],
                    ) as post,
                    patch("socket.create_connection"),
                ):
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    historico = [
                        {
                            "role": role,
                            "content": f"Mensagem antiga {index}",
                        }
                        for index in range(8)
                        for role in ("user", "assistant")
                    ]
                    tamanho_historico = len(historico)
                    app.session_state["messages"] = historico
                    app.chat_input[0].set_value("Nova pergunta").run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertEqual(post.call_count, 2)
                mensagens_iniciais = post.call_args_list[0].kwargs["json"]["contents"]
                mensagens_repeticao = post.call_args_list[1].kwargs["json"]["contents"]
                self.assertLessEqual(len(mensagens_iniciais), 12)
                self.assertLess(len(mensagens_iniciais), tamanho_historico + 1)
                self.assertLess(len(mensagens_repeticao), len(mensagens_iniciais))
                self.assertEqual(
                    mensagens_repeticao[-1]["parts"][0]["text"],
                    "Nova pergunta",
                )
                self.assertEqual(
                    app.session_state["messages"][-1]["content"],
                    "Resposta após reduzir o contexto.",
                )
                self.assertEqual(
                    len(app.session_state["messages"]),
                    tamanho_historico + 2,
                )
            finally:
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_chat_retries_groq_tpm_request_size_errors_with_recent_messages(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        error_response = requests.Response()
        error_response.status_code = 502
        error_response._content = json.dumps(
            {
                "error": {
                    "message": (
                        "Gemini request too large for model because the token limit "
                        "was exceeded."
                    )
                }
            }
        ).encode("utf-8")
        success_response = Mock()
        success_response.raise_for_status.return_value = None
        success_response.json.return_value = {
            "candidates": [{
                "content": {"parts": [{"text": "Resposta após reduzir o pedido."}]},
            }]
        }

        with tempfile.TemporaryDirectory() as directory:
            os.environ["OMNI_MEMORY_DIR"] = str(Path(directory) / "memory")
            try:
                with (
                    patch(
                        "services.omni_service._HTTP_SESSION.post",
                        side_effect=[error_response, success_response],
                    ) as post,
                    patch("socket.create_connection"),
                ):
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    historico = [
                        {"role": role, "content": f"Mensagem {index}"}
                        for index in range(8)
                        for role in ("user", "assistant")
                    ]
                    app.session_state["messages"] = historico
                    app.chat_input[0].set_value("Nova pergunta").run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertEqual(post.call_count, 2)
                mensagens_iniciais = post.call_args_list[0].kwargs["json"]["contents"]
                mensagens_repeticao = post.call_args_list[1].kwargs["json"]["contents"]
                self.assertLess(len(mensagens_repeticao), len(mensagens_iniciais))
                self.assertEqual(
                    mensagens_repeticao[-1]["parts"][0]["text"],
                    "Nova pergunta",
                )
                self.assertEqual(
                    app.session_state["messages"][-1]["content"],
                    "Resposta após reduzir o pedido.",
                )
            finally:
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_local_task_form_saves_deadline_and_priority(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        with tempfile.TemporaryDirectory() as directory:
            memory_dir = Path(directory) / "memory"
            os.environ["OMNI_MEMORY_DIR"] = str(memory_dir)
            try:
                app = AppTest.from_file(
                    str(Path(__file__).resolve().parents[1] / "app.py"),
                    default_timeout=20,
                ).run()
                app.radio(key="workspace_navigation").set_value(
                    "Central do agente"
                ).run()
                next(
                    widget for widget in app.text_input if widget.label == "Nova tarefa"
                ).set_value("Preparar entrevista")
                next(
                    widget for widget in app.checkbox if widget.label == "Definir prazo"
                ).set_value(True).run()
                next(
                    widget for widget in app.date_input if widget.label == "Prazo"
                ).set_value(date(2026, 11, 5))
                next(
                    widget for widget in app.selectbox if widget.label == "Prioridade"
                ).set_value("Alta")
                next(
                    button
                    for button in app.button
                    if button.label == "Adicionar tarefa"
                ).click().run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                task = AgentStore(
                    memory_dir / "omni_agent.sqlite3"
                ).list_tasks()[0]
                self.assertEqual(task["title"], "Preparar entrevista")
                self.assertEqual(task["due_date"], "2026-11-05")
                self.assertEqual(task["priority"], "Alta")
            finally:
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_autonomous_task_can_resume_from_local_checkpoint(self):
        names = ("OMNI_MEMORY_DIR", "OMNI_PROJECT_DIR")
        previous_values = {name: os.environ.get(name) for name in names}
        with tempfile.TemporaryDirectory() as directory:
            memory_dir = Path(directory) / "memory"
            project_root = Path(directory) / "workspace"
            project_root.mkdir()
            os.environ["OMNI_MEMORY_DIR"] = str(memory_dir)
            os.environ["OMNI_PROJECT_DIR"] = str(project_root)
            try:
                store = AgentStore(memory_dir / "omni_agent.sqlite3")
                store.save_autonomy_job(
                    {
                        "id": "resume-test",
                        "goal": "Retomar criação de tarefa",
                        "project_root": str(project_root),
                        "steps": [
                            {
                                "action": "create_tasks",
                                "title": "Criar tarefa local",
                                "params": {"titles": ["Revisar currículo"]},
                            }
                        ],
                        "next_step": 0,
                        "results": [],
                        "approved_steps": [],
                        "pending_approval": None,
                        "status": "running",
                        "current_step_started": 0,
                    }
                )
                app = AppTest.from_file(
                    str(Path(__file__).resolve().parents[1] / "app.py"),
                    default_timeout=20,
                ).run()
                app.radio(key="workspace_navigation").set_value(
                    "Central do agente"
                ).run()

                self.assertEqual(
                    app.session_state["autonomous_job"]["status"],
                    "paused",
                )
                self.assertFalse(store.list_tasks())
                next(
                    button
                    for button in app.button
                    if button.label == "Retomar tarefa salva"
                ).click().run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertEqual(
                    app.session_state["autonomous_job"]["status"],
                    "completed",
                )
                self.assertEqual(store.list_tasks()[0]["title"], "Revisar currículo")
            finally:
                for name, value in previous_values.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value

    def test_autonomous_plan_cannot_use_an_unselected_capability(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        response = Mock()
        response.json.return_value = {
            "candidates": [{
                "content": {"parts": [{"text": json.dumps({
                    "steps": [{
                        "action": "web_search",
                        "title": "Pesquisar",
                        "params": {"query": "consulta não autorizada"},
                    }]
                })}]},
            }]
        }
        response.raise_for_status.return_value = None

        with tempfile.TemporaryDirectory() as directory:
            memory_dir = Path(directory) / "memory"
            os.environ["OMNI_MEMORY_DIR"] = str(memory_dir)
            try:
                with patch(
                    "services.omni_service._HTTP_SESSION.post",
                    return_value=response,
                ) as post:
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    app.radio(key="workspace_navigation").set_value(
                        "Central do agente"
                    ).run()
                    app.multiselect(key="autonomy_capabilities").set_value(
                        ["create_tasks"]
                    ).run()
                    app.text_area[1].set_value("Pesquise sem permitir buscas.")
                    next(
                        button
                        for button in app.button
                        if button.label == "Autorizar e executar pedido"
                    ).click().run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertEqual(post.call_count, 1)
                self.assertIsNone(app.session_state["autonomous_job"])
                self.assertTrue(app.error)
                self.assertFalse(
                    AgentStore(memory_dir / "omni_agent.sqlite3").list_tasks()
                )
            finally:
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_autonomous_file_creation_stays_in_selected_workspace(self):
        names = ("OMNI_MEMORY_DIR", "OMNI_PROJECT_DIR")
        previous_values = {name: os.environ.get(name) for name in names}
        plan_response = Mock()
        plan_response.json.return_value = {
            "candidates": [{
                "content": {"parts": [{"text": json.dumps({
                    "steps": [{
                        "action": "write_file",
                        "title": "Criar rascunho",
                        "params": {
                            "path": "notes/summary.md",
                            "content": "# Rascunho\n\nConteúdo autorizado.",
                        },
                    }]
                })}]},
            }]
        }
        plan_response.raise_for_status.return_value = None

        with tempfile.TemporaryDirectory() as directory:
            memory_dir = Path(directory) / "memory"
            project_root = Path(directory) / "workspace"
            project_root.mkdir()
            os.environ["OMNI_MEMORY_DIR"] = str(memory_dir)
            os.environ["OMNI_PROJECT_DIR"] = str(project_root)
            try:
                with patch(
                    "services.omni_service._HTTP_SESSION.post",
                    return_value=plan_response,
                ):
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    app.radio(key="workspace_navigation").set_value(
                        "Central do agente"
                    ).run()
                    app.text_area[1].set_value("Crie um rascunho no projeto.")
                    next(
                        button
                        for button in app.button
                        if button.label == "Autorizar e executar pedido"
                    ).click().run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertEqual(
                    (project_root / "notes" / "summary.md").read_text(
                        encoding="utf-8"
                    ),
                    "# Rascunho\n\nConteúdo autorizado.",
                )
                self.assertEqual(
                    app.session_state["autonomous_job"]["status"],
                    "completed",
                )
            finally:
                for name, value in previous_values.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value

    def test_autonomous_web_search_waits_for_explicit_confirmation(self):
        names = ("OMNI_MEMORY_DIR", "TAVILY_API_KEY", "OMNI_SEARCH_API_KEY")
        previous_values = {name: os.environ.get(name) for name in names}
        plan_response = Mock()
        plan_response.json.return_value = {
            "candidates": [{
                "content": {"parts": [{"text": json.dumps({
                    "steps": [{
                        "action": "web_search",
                        "title": "Pesquisar fontes",
                        "params": {"query": "fontes sobre dados abertos"},
                    }]
                })}]},
            }]
        }
        plan_response.raise_for_status.return_value = None
        search_response = Mock()
        search_response.json.return_value = {
            "results": [
                {
                    "title": "Fonte confiável",
                    "url": "https://example.com/report",
                    "content": "Resumo da fonte.",
                }
            ]
        }
        search_response.raise_for_status.return_value = None

        with tempfile.TemporaryDirectory() as directory:
            os.environ["OMNI_MEMORY_DIR"] = str(Path(directory) / "memory")
            os.environ["TAVILY_API_KEY"] = "test-key"
            os.environ.pop("OMNI_SEARCH_API_KEY", None)
            try:
                with (
                    patch(
                        "services.omni_service._HTTP_SESSION.post",
                        return_value=plan_response,
                    ) as gemini_post,
                    patch(
                        "requests.post",
                        return_value=search_response,
                    ) as search_post,
                ):
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    app.radio(key="workspace_navigation").set_value(
                        "Central do agente"
                    ).run()
                    app.text_area[1].set_value("Pesquise fontes sobre dados abertos.")
                    next(
                        button
                        for button in app.button
                        if button.label == "Autorizar e executar pedido"
                    ).click().run()

                    self.assertFalse(app.exception, [e.message for e in app.exception])
                    self.assertEqual(gemini_post.call_count, 1)
                    self.assertEqual(
                        app.session_state["autonomous_job"]["status"],
                        "awaiting_approval",
                    )

                    next(
                        checkbox
                        for checkbox in app.checkbox
                        if checkbox.label == "Entendo esta ação e autorizo sua execução."
                    ).check().run()
                    self.assertEqual(gemini_post.call_count, 1)

                    next(
                        button
                        for button in app.button
                        if button.label == "Autorizar esta ação e continuar"
                    ).click().run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertEqual(gemini_post.call_count, 1)
                self.assertEqual(search_post.call_count, 1)
                self.assertEqual(
                    app.session_state["autonomous_job"]["status"],
                    "completed",
                )
                self.assertEqual(                search_post.call_args.args[0], "https://api.tavily.com/search")
            finally:
                for name, value in previous_values.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value

    def test_autonomous_task_executes_only_its_authorized_local_action(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")
        plan = {
            "steps": [
                {
                    "action": "create_tasks",
                    "title": "Salvar etapas",
                    "params": {"titles": ["Revisar requisitos", "Preparar rascunho"]},
                }
            ]
        }
        response = Mock()
        response.json.return_value = {
            "candidates": [{
                "content": {"parts": [{"text": json.dumps(plan)}]},
            }]
        }
        response.raise_for_status.return_value = None

        with tempfile.TemporaryDirectory() as directory:
            memory_dir = Path(directory) / "memory"
            os.environ["OMNI_MEMORY_DIR"] = str(memory_dir)
            try:
                with patch(
                    "services.omni_service._HTTP_SESSION.post",
                    return_value=response,
                ) as post:
                    app = AppTest.from_file(
                        str(Path(__file__).resolve().parents[1] / "app.py"),
                        default_timeout=20,
                    ).run()
                    app.radio(key="workspace_navigation").set_value(
                        "Central do agente"
                    ).run()
                    app.text_area[1].set_value(
                        "Organize o trabalho em tarefas locais."
                    )
                    next(
                        button
                        for button in app.button
                        if button.label == "Autorizar e executar pedido"
                    ).click().run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertEqual(post.call_count, 1)
                tasks = AgentStore(memory_dir / "omni_agent.sqlite3").list_tasks()
                self.assertEqual(
                    {task["title"] for task in tasks},
                    {"Revisar requisitos", "Preparar rascunho"},
                )
                self.assertTrue(
                    any("Pedido concluído." in element.value for element in app.success)
                )
            finally:
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_job_search_includes_all_requested_areas_and_roles(self):
        previous_memory_dir = os.environ.get("OMNI_MEMORY_DIR")

        with tempfile.TemporaryDirectory() as directory:
            os.environ["OMNI_MEMORY_DIR"] = str(Path(directory) / "memory")
            try:
                app = AppTest.from_file(
                    str(Path(__file__).resolve().parents[1] / "app.py"),
                    default_timeout=20,
                ).run()
                app.radio(key="workspace_navigation").set_value(
                    "Central global de vagas"
                ).run()

                self.assertFalse(app.exception, [e.message for e in app.exception])
                areas = next(
                    widget
                    for widget in app.multiselect
                    if widget.label == "Áreas profissionais para buscar"
                )
                self.assertEqual(len(areas.options), 6)
                self.assertEqual(list(areas.value), list(areas.options))

                conteudo_exibido = "\n".join(
                    elemento.value for elemento in app.markdown
                )
                for cargo in (
                    "Data Analyst",
                    "Python Developer",
                    "Clinical Data Analyst",
                    "LLM Evaluator",
                    "Technical Writer",
                    "Operations Analyst",
                ):
                    self.assertIn(cargo, conteudo_exibido)
            finally:
                if previous_memory_dir is None:
                    os.environ.pop("OMNI_MEMORY_DIR", None)
                else:
                    os.environ["OMNI_MEMORY_DIR"] = previous_memory_dir

    def test_sidebar_shutdown_opens_confirmation_dialog(self):
        previous_values = {
            name: os.environ.get(name)
            for name in (
                "OMNI_MEMORY_DIR",
                "OMNI_DESKTOP_CONTROL_URL",
                "OMNI_DESKTOP_CONTROL_TOKEN",
            )
        }

        with tempfile.TemporaryDirectory() as directory:
            os.environ["OMNI_MEMORY_DIR"] = str(Path(directory) / "memory")
            os.environ["OMNI_DESKTOP_CONTROL_URL"] = "http://127.0.0.1/shutdown"
            os.environ["OMNI_DESKTOP_CONTROL_TOKEN"] = "ui-test-token"
            try:
                app = AppTest.from_file(
                    str(Path(__file__).resolve().parents[1] / "app.py"),
                    default_timeout=20,
                ).run()
                self.assertFalse(app.exception, [e.message for e in app.exception])
                next(
                    button
                    for button in app.sidebar.button
                    if button.label == "Encerrar AlisMind"
                ).click().run()
                checkbox = next(
                    checkbox
                    for checkbox in app.checkbox
                    if checkbox.label == "Sim, quero encerrar o AlisMind."
                )
                shutdown_button = next(
                    button
                    for button in app.button
                    if button.label == "Encerrar programa"
                )
                self.assertFalse(checkbox.value)
                self.assertTrue(shutdown_button.disabled)
                self.assertFalse(app.exception, [e.message for e in app.exception])
            finally:
                for name, value in previous_values.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value


if __name__ == "__main__":
    unittest.main()
