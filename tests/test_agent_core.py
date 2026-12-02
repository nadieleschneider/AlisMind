import base64
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests
from pypdf import PdfWriter

from agent_core import (
    AgentStore,
    CHAT_SYSTEM_PROMPT,
    MAX_COMPARISON_CHARS,
    MAX_EXTRACTED_TEXT_CHARS,
    build_chat_content,
    chat_request_timeout,
    compare_text_documents,
    extract_uploaded_text,
    format_chat_export,
    is_career_related_context,
    parse_plan,
    select_chat_model,
    search_web_tavily,
    split_text_into_chunks,
    trim_chat_history,
    uploaded_image_data_url,
)
from services.omni_service import (
    ATTACHMENT_ANALYSIS_CHUNK_CHARS,
    MAX_ATTACHMENT_ANALYSIS_CHARS,
    analyze_large_attachment_context,
    call_omni,
    omni_retry_after_seconds,
    OmniServiceError,
)


class UploadedTextTests(unittest.TestCase):
    def upload(self, name, content):
        return SimpleNamespace(name=name, getvalue=lambda: content)

    def test_extracts_source_code_and_sql_without_extension_allowlist(self):
        self.assertEqual(
            extract_uploaded_text(
                self.upload("main.py", b"print('hello')\n")
            ),
            "print('hello')\n",
        )
        self.assertEqual(
            extract_uploaded_text(
                self.upload("schema.sql", b"SELECT * FROM students;\n")
            ),
            "SELECT * FROM students;\n",
        )
        self.assertEqual(
            extract_uploaded_text(self.upload("server.conf", b"port=8080")),
            "port=8080",
        )

    def test_extracts_utf16_text_and_spreadsheet_cells(self):
        self.assertEqual(
            extract_uploaded_text(self.upload("anotacoes.txt", "UTF-16".encode("utf-16"))),
            "UTF-16",
        )
        content = io.BytesIO()
        with zipfile.ZipFile(content, "w") as archive:
            archive.writestr(
                "xl/sharedStrings.xml",
                '<sst xmlns="urn:spreadsheet"><si><t>Nome</t></si>'
                "<si><t>Ana</t></si></sst>",
            )
            archive.writestr(
                "xl/worksheets/sheet1.xml",
                '<worksheet xmlns="urn:spreadsheet"><row>'
                '<c r="A1" t="s"><v>0</v></c>'
                '<c r="A2" t="s"><v>1</v></c>'
                "</row></worksheet>",
            )

        self.assertEqual(
            extract_uploaded_text(self.upload("dados.xlsx", content.getvalue())),
            "Nome\nAna",
        )

    def test_extracts_text_from_word_document(self):
        content = io.BytesIO()
        with zipfile.ZipFile(content, "w") as archive:
            archive.writestr(
                "word/document.xml",
                '<document xmlns:w="urn:word"><w:p><w:r><w:t>Projeto '
                "Python</w:t></w:r></w:p></document>",
            )

        self.assertEqual(
            extract_uploaded_text(self.upload("relatorio.docx", content.getvalue())),
            "Projeto Python",
        )

    def test_explains_when_a_pdf_has_no_selectable_text(self):
        content = io.BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=595, height=842)
        writer.write(content)

        with self.assertRaisesRegex(ValueError, "OCR|digitalizado"):
            extract_uploaded_text(self.upload("curriculo.pdf", content.getvalue()))

    def test_rejects_binary_files_with_a_helpful_message(self):
        with self.assertRaisesRegex(ValueError, "binário"):
            extract_uploaded_text(self.upload("programa.exe", b"\x00\x01\x02"))

    def test_splits_long_text_without_losing_content(self):
        text = ("linha\n" * (ATTACHMENT_ANALYSIS_CHUNK_CHARS // 6)) + "fim"

        chunks = split_text_into_chunks(text, ATTACHMENT_ANALYSIS_CHUNK_CHARS)

        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(chunks), text)
        self.assertTrue(all(len(chunk) <= ATTACHMENT_ANALYSIS_CHUNK_CHARS for chunk in chunks))

    @patch("services.omni_service.call_omni", return_value="Síntese do trecho.")
    def test_large_attachment_is_summarized_in_multiple_requests(self, call):
        content = "x" * (ATTACHMENT_ANALYSIS_CHUNK_CHARS + 1)

        summary = analyze_large_attachment_context(
            "Analise o código",
            content,
            model_name="local-model",
        )

        self.assertEqual(call.call_count, 2)
        self.assertIn("Trecho 1 de 2", summary)
        self.assertIn("Trecho 2 de 2", summary)
        self.assertEqual(call.call_args.kwargs["model_name"], "local-model")

    @patch(
        "services.omni_service.call_omni",
        return_value="⚠️ Não foi possível conectar à API oficial do Gemini.",
    )
    def test_large_attachment_analysis_surfaces_provider_errors(self, call):
        content = "x" * (ATTACHMENT_ANALYSIS_CHUNK_CHARS + 1)

        with self.assertRaisesRegex(OmniServiceError, "Não foi possível conectar"):
            analyze_large_attachment_context("Analise", content)

    @patch("services.omni_service.call_omni")
    def test_large_attachment_analysis_rejects_content_over_total_limit(self, call):
        content = "x" * (MAX_ATTACHMENT_ANALYSIS_CHARS + 1)

        with self.assertRaisesRegex(ValueError, "300,000 caracteres"):
            analyze_large_attachment_context("Analise", content)

        call.assert_not_called()

    def test_builds_multimodal_message_with_uploaded_png(self):
        image_bytes = b"\x89PNG\r\n\x1a\nimage"
        data_url = uploaded_image_data_url(self.upload("tela.png", image_bytes))

        self.assertTrue(data_url.startswith("data:image/png;base64,"))
        encoded_image = data_url.partition(",")[2]
        self.assertEqual(base64.b64decode(encoded_image), image_bytes)
        self.assertEqual(
            build_chat_content("Descreva esta tela.", [data_url]),
            [
                {"type": "text", "text": "Descreva esta tela."},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        )

    def test_chat_request_timeout_is_longer_when_messages_include_an_image(self):
        image_message = {
            "role": "user",
            "content": build_chat_content(
                "Descreva esta tela.",
                ["data:image/png;base64,cG5n"],
            ),
        }

        self.assertEqual(chat_request_timeout([{"role": "user", "content": "Oi"}]), (5, 45))
        self.assertEqual(chat_request_timeout([image_message]), (5, 60))

    @patch("services.omni_service.get_api_key", return_value="test-key")
    @patch(
        "services.omni_service._HTTP_SESSION.post",
        side_effect=requests.exceptions.ReadTimeout,
    )
    def test_chat_timeout_message_reports_the_configured_duration(self, post, api_key):
        response = call_omni([{"role": "user", "content": "Oi"}])

        self.assertIn("45 segundos", response)
        self.assertEqual(post.call_args.kwargs["timeout"], (5, 45))

    @patch("services.omni_service.get_api_key", return_value="test-key")
    @patch("services.omni_service._HTTP_SESSION.post")
    def test_gemini_success_translates_system_and_conversation_roles(
        self,
        post,
        api_key,
    ):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "candidates": [{
                "content": {"parts": [{"text": "Olá!"}]},
            }],
        }
        post.return_value = response

        result = call_omni(
            [
                {"role": "system", "content": "Responda em português."},
                {"role": "user", "content": "Oi"},
                {"role": "assistant", "content": "Bom dia."},
                {"role": "user", "content": "Como vai?"},
            ],
            model_name="auto",
            temperature=0.25,
            max_tokens=123,
        )

        self.assertEqual(result, "Olá!")
        url = post.call_args.args[0]
        payload = post.call_args.kwargs["json"]
        self.assertEqual(
            url,
            "https://generativelanguage.googleapis.com/v1beta/models/"
            "gemini-3.5-flash-lite:generateContent",
        )
        self.assertEqual(
            payload["systemInstruction"],
            {"parts": [{"text": "Responda em português."}]},
        )
        self.assertEqual(
            [message["role"] for message in payload["contents"]],
            ["user", "model", "user"],
        )
        self.assertEqual(
            payload["generationConfig"],
            {"temperature": 0.25, "maxOutputTokens": 123},
        )
        self.assertEqual(
            post.call_args.kwargs["headers"]["x-goog-api-key"],
            "test-key",
        )

    @patch("services.omni_service.get_api_key", return_value="test-key")
    @patch("services.omni_service._HTTP_SESSION.post")
    def test_custom_model_name_does_not_duplicate_models_path(self, post, api_key):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "OK"}]}}],
        }
        post.return_value = response

        call_omni(
            [{"role": "user", "content": "Oi"}],
            model_name="models/gemini-3.5-flash-lite",
        )

        self.assertEqual(
            post.call_args.args[0],
            "https://generativelanguage.googleapis.com/v1beta/models/"
            "gemini-3.5-flash-lite:generateContent",
        )

    @patch("services.omni_service.get_api_key", return_value="test-key")
    @patch("services.omni_service._HTTP_SESSION.post")
    def test_gemini_request_encodes_data_url_as_inline_data(self, post, api_key):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "Imagem descrita."}]}}],
        }
        post.return_value = response
        image_data_url = "data:image/png;base64,aGVsbG8="

        result = call_omni(
            [{
                "role": "user",
                "content": build_chat_content("Descreva.", [image_data_url]),
            }],
        )

        self.assertEqual(result, "Imagem descrita.")
        parts = post.call_args.kwargs["json"]["contents"][0]["parts"]
        self.assertEqual(parts[0], {"text": "Descreva."})
        self.assertEqual(
            parts[1],
            {"inlineData": {"mimeType": "image/png", "data": "aGVsbG8="}},
        )

    @patch("services.omni_service.get_api_key", return_value=None)
    @patch("services.omni_service._HTTP_SESSION.post")
    def test_gemini_missing_api_key_is_explained_without_a_request(
        self,
        post,
        api_key,
    ):
        result = call_omni([{"role": "user", "content": "Oi"}])

        self.assertIn("GEMINI_API_KEY", result)
        post.assert_not_called()

    @patch("services.omni_service.get_api_key", return_value="test-key")
    @patch("services.omni_service._HTTP_SESSION.post")
    def test_gemini_rate_limit_returns_a_friendly_message(self, post, api_key):
        error_response = Mock()
        error_response.status_code = 429
        error_response.raise_for_status.side_effect = requests.HTTPError(
            response=error_response,
        )
        post.return_value = error_response

        result = call_omni([{"role": "user", "content": "Oi"}])

        self.assertIn("limite", result)
        self.assertIn("tente novamente", result)
        self.assertEqual(post.call_count, 1)

    @patch("services.omni_service.get_api_key", return_value="test-key")
    @patch("services.omni_service._HTTP_SESSION.post")
    def test_gemini_404_explains_that_the_model_may_be_unavailable(
        self,
        post,
        api_key,
    ):
        error_response = Mock()
        error_response.status_code = 404
        error_response.raise_for_status.side_effect = requests.HTTPError(
            response=error_response,
        )
        post.return_value = error_response

        result = call_omni([{"role": "user", "content": "Oi"}])

        self.assertIn("modelo Gemini", result)
        self.assertIn("gemini-3.5-flash-lite", result)

    def test_chat_history_is_bounded_and_keeps_the_latest_message(self):
        messages = [
            {"role": "user", "content": "x" * 12_001},
            {"role": "assistant", "content": "resposta antiga"},
            {"role": "user", "content": "pergunta recente"},
            {"role": "assistant", "content": "resposta recente"},
            {"role": "user", "content": "pergunta atual"},
        ]

        trimmed = trim_chat_history(messages)

        self.assertEqual(
            trimmed,
            messages[-3:],
        )
        self.assertEqual(messages[-1]["content"], "pergunta atual")
        self.assertEqual(len(trimmed), 3)

    def test_chat_history_caps_message_count(self):
        messages = [
            {"role": "user", "content": f"mensagem {index}"}
            for index in range(20)
        ]

        trimmed = trim_chat_history(messages)

        self.assertEqual(len(trimmed), 12)
        self.assertEqual(trimmed[-1]["content"], "mensagem 19")

    def test_chat_history_keeps_earlier_topic_after_a_long_assistant_response(self):
        messages = [
            {"role": "user", "content": "Estamos revisando a cláusula de inércia."},
            {"role": "assistant", "content": "Resposta detalhada. " * 900},
            {"role": "user", "content": "Falta acrescentar algo?"},
        ]

        trimmed = trim_chat_history(messages)

        self.assertEqual(trimmed[0]["role"], "user")
        self.assertIn("cláusula de inércia", trimmed[0]["content"])
        self.assertEqual(trimmed[-1]["content"], "Falta acrescentar algo?")
        self.assertLessEqual(
            sum(len(message["content"]) for message in trimmed[:-1]),
            12_000,
        )

    def test_chat_system_prompt_requires_continuity_and_contextual_questions(self):
        self.assertIn("Mantenha continuidade estrita", CHAT_SYSTEM_PROMPT)
        self.assertIn("use o histórico fornecido", CHAT_SYSTEM_PROMPT)
        self.assertIn("ancore a pergunta no tema ativo", CHAT_SYSTEM_PROMPT)
        self.assertIn(
            "Nunca sugira currículo, vaga ou entrevista como tema padrão",
            CHAT_SYSTEM_PROMPT,
        )
        self.assertIn(
            "nunca devem mudar ou dominar uma conversa geral",
            CHAT_SYSTEM_PROMPT,
        )
        self.assertIn("Não afirme ter acesso a outras conversas", CHAT_SYSTEM_PROMPT)

    def test_career_context_detection_does_not_match_unrelated_uses_of_job_terms(self):
        self.assertFalse(is_career_related_context("Preciso de uma vaga na garagem."))
        self.assertFalse(is_career_related_context("Faça uma entrevista com a artista."))
        self.assertTrue(is_career_related_context("Quero uma vaga de emprego."))
        self.assertTrue(is_career_related_context("Revise meu currículo para ATS."))

    @patch("services.omni_service.get_api_key", return_value="test-key")
    @patch("services.omni_service._HTTP_SESSION.post")
    def test_provider_size_retry_keeps_subject_and_previous_exchange_in_payload(
        self,
        post,
        api_key,
    ):
        size_error_response = Mock()
        size_error_response.status_code = 400
        size_error_response.json.return_value = {
            "error": {"message": "input token count exceeds the limit"},
        }
        size_error_response.raise_for_status.side_effect = requests.HTTPError(
            response=size_error_response,
        )
        success_response = Mock()
        success_response.raise_for_status.return_value = None
        success_response.json.return_value = {
            "candidates": [{
                "content": {"parts": [{"text": "Ainda podemos revisar a cláusula."}]},
            }],
        }
        post.side_effect = [size_error_response, success_response]
        messages = [
            {"role": "system", "content": "Continue o assunto."},
            {"role": "user", "content": "Tema antigo"},
            {"role": "assistant", "content": "Resposta antiga"},
            {"role": "user", "content": "Estamos discutindo o contrato."},
            {"role": "assistant", "content": "A cláusula de 50% está coberta."},
            {"role": "user", "content": "Falta algo?"},
        ]

        result = call_omni(messages)

        self.assertIn("cláusula", result)
        self.assertEqual(post.call_count, 2)
        retry_payload = post.call_args.kwargs["json"]
        retry_contents = retry_payload["contents"]
        self.assertEqual(
            [message["role"] for message in retry_contents],
            ["user", "model", "user"],
        )
        retry_text = [
            part["text"]
            for message in retry_contents
            for part in message["parts"]
            if "text" in part
        ]
        self.assertIn("Estamos discutindo o contrato.", retry_text)
        self.assertIn("A cláusula de 50% está coberta.", retry_text)
        self.assertIn("Falta algo?", retry_text)
        self.assertNotIn("Tema antigo", retry_text)

    def test_selects_vision_model_only_for_messages_with_images(self):
        self.assertEqual(select_chat_model("auto", " vision-model ", True), "vision-model")
        self.assertEqual(select_chat_model("auto", "vision-model", False), "auto")
        self.assertEqual(select_chat_model("gemini-2.5-pro", "", True), "gemini-2.5-pro")

    def test_reads_bounded_retry_delay_from_overloaded_provider_response(self):
        response = SimpleNamespace(
            status_code=503,
            json=lambda: {"error": {"retry_after": 24}},
            headers={},
        )
        self.assertEqual(omni_retry_after_seconds(response), 24)

        response.status_code = 429
        self.assertIsNone(omni_retry_after_seconds(response))
        response.status_code = 503
        response.json = lambda: {"error": {"retry_after": 120}}
        self.assertIsNone(omni_retry_after_seconds(response))

    def test_rejects_invalid_image_extension_and_contents(self):
        with self.assertRaisesRegex(ValueError, "PNG, JPG, GIF ou WebP"):
            uploaded_image_data_url(self.upload("foto.bmp", b"BM image"))
        with self.assertRaisesRegex(ValueError, "imagem válida"):
            uploaded_image_data_url(self.upload("foto.png", b"not an image"))


class AgentStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = AgentStore(Path(self.temp_dir.name) / "agent.sqlite3")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_profile_memories_and_document_context_persist(self):
        self.store.save_profile("Experiência profissional com Python.")
        self.store.add_memory("Prefere exemplos práticos")
        self.store.add_document("notas.txt", "Projeto de análise usando Python e SQL.")

        context = self.store.build_context("Currículo para vaga Python", max_chars=5000)

        self.assertIn("Experiência profissional com Python", context)
        self.assertIn("Prefere exemplos práticos", context)
        self.assertIn("notas.txt", context)
        self.assertEqual(len(self.store.search_documents("Python")), 1)

    def test_career_profile_memories_and_documents_are_omitted_from_general_topics(self):
        self.store.save_profile("Currículo com experiência em análise de vagas ATS.")
        self.store.add_memory("Está buscando uma vaga de analista.")
        self.store.add_memory("Prefere respostas com exemplos práticos.")
        self.store.add_document(
            "curriculo.txt",
            "Projeto de análise de contrato; currículo preparado para ATS.",
        )

        context = self.store.build_context(
            "Explique a análise do projeto e do contrato.",
            max_chars=5000,
        )

        self.assertNotIn("Currículo com experiência", context)
        self.assertNotIn("vaga de analista", context)
        self.assertNotIn("curriculo.txt", context)
        self.assertIn("exemplos práticos", context)

    def test_task_status_is_validated_and_persisted(self):
        self.store.add_tasks(["Pesquisar requisitos", "Criar protótipo"])
        task = self.store.list_tasks()[0]

        self.store.update_task_status(task["id"], "Em andamento")

        self.assertEqual(self.store.list_tasks()[0]["status"], "Em andamento")
        with self.assertRaises(ValueError):
            self.store.update_task_status(task["id"], "Executar automaticamente")

    def test_tasks_keep_optional_deadlines_and_priorities(self):
        self.store.add_tasks(
            ["Entregar relatório"],
            due_date="2026-11-05",
            priority="Alta",
        )
        task = self.store.list_tasks()[0]

        self.assertEqual(task["due_date"], "2026-11-05")
        self.assertEqual(task["priority"], "Alta")
        self.store.update_task_details(task["id"], None, "Baixa")
        updated = self.store.list_tasks()[0]
        self.assertIsNone(updated["due_date"])
        self.assertEqual(updated["priority"], "Baixa")
        with self.assertRaises(ValueError):
            self.store.add_tasks(["Inválida"], due_date="05/11/2026")

    def test_consulted_sources_keep_only_safe_http_links(self):
        count = self.store.add_consulted_sources(
            "pesquisa segura",
            [
                {
                    "title": "Fonte válida",
                    "url": "https://example.com/artigo",
                    "content": "Resumo",
                },
                {"title": "Link inseguro", "url": "javascript:alert(1)"},
            ],
        )

        self.assertEqual(count, 1)
        sources = self.store.list_consulted_sources()
        self.assertEqual(sources[0]["query"], "pesquisa segura")
        self.assertEqual(sources[0]["url"], "https://example.com/artigo")

    def test_prompt_favorites_can_be_saved_updated_and_deleted(self):
        template_id = self.store.save_prompt_template(
            "Revisão natural",
            "Revise este texto.",
        )
        self.store.save_prompt_template(
            "revisão natural",
            "Revise sem alterar meu tom.",
        )

        templates = self.store.list_prompt_templates()
        self.assertEqual(len(templates), 1)
        self.assertEqual(templates[0]["id"], template_id)
        self.assertEqual(templates[0]["prompt"], "Revise sem alterar meu tom.")
        self.store.delete_prompt_template(template_id)
        self.assertFalse(self.store.list_prompt_templates())
        with self.assertRaises(ValueError):
            self.store.save_prompt_template("   ", "Texto")

    def test_autonomous_job_checkpoints_resume_as_paused_after_restart(self):
        job = {
            "id": "job-1",
            "status": "running",
            "next_step": 1,
            "steps": [{"title": "Uma etapa"}, {"title": "Próxima etapa"}],
            "current_step_started": 1,
        }
        self.store.save_autonomy_job(job)

        restored = self.store.load_autonomy_job()

        self.assertEqual(restored["status"], "paused")
        self.assertEqual(restored["interrupted_step"], 1)
        self.assertEqual(restored["next_step"], 1)
        self.assertEqual(self.store.load_autonomy_job()["status"], "paused")

    def test_existing_task_database_is_migrated_without_losing_tasks(self):
        legacy_path = Path(self.temp_dir.name) / "legacy.sqlite3"
        connection = sqlite3.connect(legacy_path)
        try:
            connection.execute(
                """
                CREATE TABLE tasks (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Pendente',
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "INSERT INTO tasks (id, title, created_at) VALUES (?, ?, ?)",
                ("existing", "Tarefa existente", "2026-10-29T10:00:00"),
            )
            connection.commit()
        finally:
            connection.close()

        migrated = AgentStore(legacy_path).list_tasks()[0]

        self.assertEqual(migrated["title"], "Tarefa existente")
        self.assertIsNone(migrated["due_date"])
        self.assertEqual(migrated["priority"], "Média")

    def test_chat_history_search_and_exports(self):
        memory_dir = Path(self.temp_dir.name)
        (memory_dir / "chat-1.json").write_text(
            '{"id":"chat-1","titulo":"Projeto","data":"2026-10-29",'
            '"mensagens":[{"role":"user","content":"revisar proposta"}]}',
            encoding="utf-8",
        )
        results = self.store.search_chat_history("proposta", memory_dir)

        self.assertEqual(results[0]["title"], "Projeto")
        self.assertIn("proposta", results[0]["snippet"])
        markdown = format_chat_export(
            "Projeto",
            [
                {"role": "user", "content": "Olá"},
                {"role": "assistant", "content": "Bom dia"},
            ],
        )
        self.assertIn("## Você\n\nOlá", markdown)
        self.assertIn("## AlisMind\n\nBom dia", markdown)
        self.assertIn("Você:\n\nOlá", format_chat_export("Projeto", [
            {"role": "user", "content": "Olá"}
        ], "txt"))

    def test_document_comparison_counts_changed_lines(self):
        result = compare_text_documents(
            "linha mantida\nlinha antiga",
            "linha mantida\nlinha nova\nlinha extra",
        )

        self.assertEqual(result["added"], 2)
        self.assertEqual(result["removed"], 1)
        self.assertIn("-linha antiga", result["diff"])
        self.assertIn("+linha nova", result["diff"])

    def test_memory_and_document_limits_are_enforced(self):
        with self.assertRaises(ValueError):
            self.store.add_memory("x" * 4001)
        with self.assertRaises(ValueError):
            self.store.add_document("empty.txt", "  ")

    def test_document_text_limit_uses_characters_not_upload_bytes(self):
        content = "x" * MAX_EXTRACTED_TEXT_CHARS
        self.store.add_document("large.txt", content)

        with self.assertRaisesRegex(
            ValueError, f"{MAX_EXTRACTED_TEXT_CHARS:,} caracteres"
        ):
            self.store.add_document("too-large.txt", content + "x")

    def test_document_comparison_limit_is_explicit(self):
        with self.assertRaisesRegex(
            ValueError, f"{MAX_COMPARISON_CHARS:,} caracteres"
        ):
            compare_text_documents("x" * (MAX_COMPARISON_CHARS + 1), "")

    def test_parse_plan_accepts_json_and_rejects_other_shapes(self):
        self.assertEqual(
            parse_plan('```json\n["Uma etapa", "Outra etapa"]\n```'),
            ["Uma etapa", "Outra etapa"],
        )
        self.assertEqual(parse_plan('{"step": "not a list"}'), [])
        self.assertEqual(parse_plan("not json"), [])


class WebSearchTests(unittest.TestCase):
    @patch("requests.post")
    def test_search_returns_cited_results(self, post):
        response = Mock()
        response.json.return_value = {
            "results": [
                {"title": "Fonte", "url": "https://example.com", "content": "Resumo"},
                {"title": "Insegura", "url": "javascript:alert(1)", "content": "Texto"},
            ]
        }
        response.raise_for_status.return_value = None
        post.return_value = response

        results = search_web_tavily("consulta", "test-key")

        self.assertEqual(results[0]["url"], "https://example.com")
        self.assertEqual(results[1]["url"], "")
        post.assert_called_once()

    def test_search_rejects_empty_queries(self):
        with self.assertRaises(ValueError):
            search_web_tavily(" ", "test-key")

    @patch("requests.post")
    def test_search_propagates_provider_failures(self, post):
        post.side_effect = requests.Timeout("timeout")

        with self.assertRaises(requests.Timeout):
            search_web_tavily("consulta", "test-key")


if __name__ == "__main__":
    unittest.main()
