import base64
import unittest
from io import BytesIO
from unittest.mock import Mock, patch

from PIL import Image

import alice_widget
from alice_widget import (
    MAX_HISTORY_MESSAGES,
    MAX_SCREENSHOT_BYTES,
    AliceFloatingWidget,
    build_widget_messages,
    screenshot_data_url,
)


class AliceWidgetTests(unittest.TestCase):
    def test_screenshot_is_encoded_in_memory_with_bounded_dimensions(self):
        screenshot = Image.new("RGB", (2400, 1200), color="white")
        data_url = screenshot_data_url(screenshot)

        self.assertTrue(data_url.startswith("data:image/jpeg;base64,"))
        image_bytes = base64.b64decode(data_url.split(",", 1)[1])
        self.assertLessEqual(len(image_bytes), MAX_SCREENSHOT_BYTES)
        with Image.open(BytesIO(image_bytes)) as encoded_image:
            self.assertLessEqual(max(encoded_image.size), 1600)

    def test_widget_keeps_only_recent_text_history_and_attaches_new_image(self):
        history = [
            {"role": "user", "content": f"Pergunta {index}"}
            for index in range(MAX_HISTORY_MESSAGES + 2)
        ]
        image_url = "data:image/jpeg;base64,c2NyZWVuc2hvdA=="

        messages = build_widget_messages(history, "O que mudou?", image_url)

        self.assertEqual(len(messages), MAX_HISTORY_MESSAGES + 1)
        self.assertEqual(messages[0]["content"], "Pergunta 2")
        self.assertEqual(messages[-1]["role"], "user")
        self.assertIn(image_url, str(messages[-1]["content"]))
        self.assertNotIn(image_url, str(messages[:-1]))

    def test_analysis_uses_the_vision_model_without_writing_the_image_to_history(self):
        image_url = "data:image/jpeg;base64,c2NyZWVuc2hvdA=="
        widget = AliceFloatingWidget.__new__(AliceFloatingWidget)
        widget.messages = [{"role": "user", "content": "Pergunta anterior"}]
        widget.closing = False
        widget._schedule_ui_update = Mock()

        with (
            patch.object(alice_widget, "MODEL_NAME", "general-model"),
            patch.object(alice_widget, "VISION_MODEL", "vision-model"),
            patch.object(alice_widget, "call_omni", return_value="Resposta") as call,
        ):
            widget._run_inference("Analise a janela", image_url)

        self.assertEqual(call.call_args.kwargs["model_name"], "vision-model")
        self.assertEqual(
            call.call_args.args[0][-1]["content"][1]["image_url"]["url"],
            image_url,
        )
        self.assertNotIn(image_url, str(widget.messages))
        widget._schedule_ui_update.assert_called_once()


if __name__ == "__main__":
    unittest.main()
