import os
from unittest import TestCase
from unittest.mock import patch

from core import ai_service


class Providers(TestCase):
    def test_selection(self):
        for provider, name in (("openai", "langchain_openai.ChatOpenAI"),
                               ("anthropic", "langchain_anthropic.ChatAnthropic"),
                               ("gemini", "core.ai_service.ChatGoogleGenerativeAI")):
            env = {"LLM_PROVIDER": provider, "LLM_MODEL": "custom",
                   provider.upper() + "_API_KEY": "dummy"}
            with patch.dict(os.environ, env, clear=True), patch(name) as factory, patch.object(ai_service, "model", None):
                self.assertIs(ai_service.initialize_model(), factory.return_value)
                self.assertEqual(factory.call_args.kwargs["model"], "custom")

    def test_missing_credentials(self):
        with patch.dict(os.environ, {"LLM_PROVIDER": "anthropic"}, clear=True):
            with self.assertRaisesRegex(ValueError, "ANTHROPIC_API_KEY"):
                ai_service.provider_settings()

    def test_client_construction_without_network(self):
        for provider in ("gemini", "anthropic", "openai"):
            env = {"LLM_PROVIDER": provider, provider.upper() + "_API_KEY": "test-only"}
            with patch.dict(os.environ, env, clear=True), patch.object(ai_service, "model", None):
                self.assertIsNotNone(ai_service.initialize_model())
