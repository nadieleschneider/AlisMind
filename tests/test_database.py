import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data.database import (
    carregar_contexto_chats_anteriores,
    carregar_mensagens,
)


class ChatHistoryPersistenceTests(unittest.TestCase):
    def test_reloads_the_complete_active_session_history_from_local_storage(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory_dir = Path(temp_dir)
            messages = [
                {"role": "user", "content": "Estamos discutindo o contrato."},
                {"role": "assistant", "content": "A cláusula de 50% está coberta."},
                {"role": "user", "content": "Falta acrescentar algo?"},
            ]
            (memory_dir / "session-1.json").write_text(
                json.dumps({
                    "id": "session-1",
                    "titulo": "Contrato",
                    "mensagens": messages,
                }),
                encoding="utf-8",
            )

            with patch("data.database.MEMORY_DIR", memory_dir):
                title, recovered_messages = carregar_mensagens("session-1")

        self.assertEqual(title, "Contrato")
        self.assertEqual(recovered_messages, messages)

    def test_explicit_previous_chat_request_recovers_relevant_local_conversation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory_dir = Path(temp_dir)
            (memory_dir / "active.json").write_text(
                json.dumps({
                    "id": "active",
                    "titulo": "Conversa atual",
                    "mensagens": [{"role": "user", "content": "Olá"}],
                }),
                encoding="utf-8",
            )
            (memory_dir / "contract.json").write_text(
                json.dumps({
                    "id": "contract",
                    "titulo": "Revisão do contrato",
                    "data": "2026-12-01",
                    "mensagens": [
                        {
                            "role": "user",
                            "content": "Vamos congelar o escopo do contrato.",
                        },
                        {
                            "role": "assistant",
                            "content": "A cláusula de inércia protege contra ghosting.",
                        },
                    ],
                }),
                encoding="utf-8",
            )
            (memory_dir / "resume.json").write_text(
                json.dumps({
                    "id": "resume",
                    "titulo": "Currículo",
                    "data": "2026-12-02",
                    "mensagens": [
                        {"role": "user", "content": "Revisar experiência profissional."},
                    ],
                }),
                encoding="utf-8",
            )

            with patch("data.database.MEMORY_DIR", memory_dir):
                context = carregar_contexto_chats_anteriores(
                    "Pode olhar conversas anteriores sobre o contrato?",
                    "active",
                )
                resume_context = carregar_contexto_chats_anteriores(
                    "Pode olhar conversas anteriores sobre currículo?",
                    "active",
                )
                unrelated_context = carregar_contexto_chats_anteriores(
                    "Pode revisar meu texto?",
                    "active",
                )

        self.assertIn("Revisão do contrato", context)
        self.assertIn("ghosting", context)
        self.assertNotIn("Currículo", context)
        self.assertIn("Currículo", resume_context)
        self.assertEqual(unrelated_context, "")


if __name__ == "__main__":
    unittest.main()
