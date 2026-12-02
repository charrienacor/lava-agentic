"""LLMGateway.chat — multi-turn contents, the fallback chain, honest
failures — exercised against a real local HTTP endpoint speaking the
same wire format as the real Gemini API."""

from __future__ import annotations

import unittest

from lava.config import Config
from lava import llm as llmmod
from lava.llm import LLMGateway, LLMUnavailable
from tests.fake_gemini import FakeGemini


def config_for(fake: FakeGemini) -> Config:
    return Config(
        llm_models=("fake-primary", "fake-fallback"),
        llm_temperature=0.02, llm_api_key="test-key",
        llm_api_url=fake.url_template)


class GatewayChatTest(unittest.TestCase):
    def setUp(self):
        self.fake = FakeGemini()
        # the retry backoff is real behavior, but 1.5s per scripted 503
        # would tax the suite — zero it for these tests only
        self._backoff = llmmod._RETRY_BACKOFF_S
        llmmod._RETRY_BACKOFF_S = 0.0

    def tearDown(self):
        self.fake.close()
        llmmod._RETRY_BACKOFF_S = self._backoff

    def test_chat_maps_roles_and_sends_history(self):
        self.fake.reply("multi-turn reply")
        gw = LLMGateway(config_for(self.fake))
        out = gw.chat([{"role": "user", "text": "hello"},
                       {"role": "assistant", "text": "hi"},
                       {"role": "user", "text": "what's 2+2?"}],
                      system="be brief")
        self.assertEqual(out, "multi-turn reply")
        body = self.fake.requests[-1]
        self.assertEqual(body["systemInstruction"]["parts"][0]["text"],
                         "be brief")
        contents = body["contents"]
        self.assertEqual([c["role"] for c in contents],
                         ["user", "model", "user"])
        self.assertEqual(contents[0]["parts"][0]["text"], "hello")
        self.assertEqual(contents[1]["parts"][0]["text"], "hi")
        self.assertEqual(contents[2]["parts"][0]["text"], "what's 2+2?")
        self.assertEqual(gw.last_model, "fake-primary")

    def test_fallback_model_answers_when_primary_fails(self):
        # a 5xx is retried ONCE on the same model before the chain
        # moves on: primary 503, primary retry 503, fallback answers
        self.fake.replies.put(RuntimeError("primary down"))
        self.fake.replies.put(RuntimeError("primary down again"))
        self.fake.replies.put("fallback reply")
        gw = LLMGateway(config_for(self.fake))
        out = gw.chat([{"role": "user", "text": "hi"}])
        self.assertEqual(out, "fallback reply")
        self.assertEqual(gw.last_model, "fake-fallback")
        self.assertEqual(len(self.fake.requests), 3)

    def test_transient_503_recovers_on_the_retry(self):
        # ONE blip on the primary: the retry lands, no fallback needed
        self.fake.replies.put(RuntimeError("blip"))
        self.fake.replies.put("primary reply")
        gw = LLMGateway(config_for(self.fake))
        out = gw.chat([{"role": "user", "text": "hi"}])
        self.assertEqual(out, "primary reply")
        self.assertEqual(gw.last_model, "fake-primary")
        self.assertEqual(len(self.fake.requests), 2)

    def test_third_model_in_the_chain_answers(self):
        # a longer chain: two models down (2 tries each = 4 failures),
        # the third carries the turn (the shipped settings.yaml has
        # three models for exactly this reason)
        cfg = Config(llm_models=("m1", "m2", "m3"),
                     llm_temperature=0.02, llm_api_key="k",
                     llm_api_url=self.fake.url_template)
        for _ in range(4):                    # m1 x2, m2 x2 — all 503
            self.fake.replies.put(RuntimeError("down"))
        self.fake.replies.put("third model reply")
        gw = LLMGateway(cfg)
        out = gw.chat([{"role": "user", "text": "hi"}])
        self.assertEqual(out, "third model reply")
        self.assertEqual(gw.last_model, "m3")
        self.assertEqual(len(self.fake.requests), 5)

    def test_thinking_budget_floor_is_sent(self):
        # thinking tokens count against maxOutputTokens — a small cap
        # returns an EMPTY completion. The gateway floors the budget.
        self.fake.reply("ok")
        gw = LLMGateway(config_for(self.fake))
        gw.chat([{"role": "user", "text": "hi"}], max_tokens=512)
        sent = self.fake.requests[-1]["generationConfig"]["maxOutputTokens"]
        self.assertGreaterEqual(sent, 4096)

    def test_empty_completion_error_names_the_reason(self):
        # a MAX_TOKENS-with-thinking response extracts to an error that
        # SAYS so — the log must explain the failure, not just date it
        payload = {"candidates": [{"finishReason": "MAX_TOKENS"}],
                   "usageMetadata": {"thoughtsTokenCount": 3968}}
        with self.assertRaises(ValueError) as ctx:
            LLMGateway._extract(payload)
        self.assertIn("finishReason MAX_TOKENS", str(ctx.exception))
        self.assertIn("thinking used 3968 tokens", str(ctx.exception))

    def test_empty_completion_trips_the_fallback(self):
        # an empty candidate set is a FAILURE for the primary (never a
        # silent empty string), and the fallback answers
        self.fake.reply("")                        # primary: empty text
        self.fake.reply("fallback answer")         # fallback: answers
        gw = LLMGateway(config_for(self.fake))
        out = gw.chat([{"role": "user", "text": "hi"}])
        self.assertEqual(out, "fallback answer")

    def test_both_models_down_raises(self):
        self.fake.fail_all = True
        gw = LLMGateway(config_for(self.fake))
        with self.assertRaises(LLMUnavailable):
            gw.chat([{"role": "user", "text": "hi"}])

    def test_legacy_pair_still_builds_a_chain(self):
        # direct construction with only the old fields keeps working:
        # the pair IS the chain (config.__post_init__ derives it)
        cfg = Config(llm_primary="old-a", llm_fallback="old-b",
                     llm_api_key="k")
        self.assertEqual(cfg.llm_models, ("old-a", "old-b"))
        self.assertEqual(cfg.llm_primary, "old-a")
        self.assertEqual(cfg.llm_fallback, "old-b")

    def test_chain_from_environment_overrides_the_file(self):
        import os
        import lava.config as cfgmod
        for var in ("LAVA_LLM_MODELS", "LAVA_LLM_PRIMARY_MODEL",
                    "LAVA_LLM_FALLBACK_MODEL", "LAVA_DOTENV"):
            os.environ.pop(var, None)
        os.environ["LAVA_LLM_MODELS"] = " env-a , env-b "
        try:
            cfg = cfgmod.Config.from_env()
        finally:
            del os.environ["LAVA_LLM_MODELS"]
        self.assertEqual(cfg.llm_models, ("env-a", "env-b"))
        self.assertEqual(cfg.llm_primary, "env-a")

    def test_shipped_settings_chain_matches_the_default(self):
        # settings.yaml and the code's fallback default must agree —
        # bare Config() means "exactly what the shipped file says"
        import lava.config as cfgmod
        self.assertEqual(Config().llm_models,
                         cfgmod._DEFAULT_LLM_MODELS)
        self.assertEqual(tuple(str(m) for m in cfgmod._mapping_get(
            cfgmod.settings(), "llm.models", "settings.yaml")),
            cfgmod._DEFAULT_LLM_MODELS)

    def test_no_key_is_unavailable(self):
        gw = LLMGateway(Config(llm_api_key=""))
        self.assertFalse(gw.available)
        with self.assertRaises(LLMUnavailable):
            gw.chat([{"role": "user", "text": "hi"}])


if __name__ == "__main__":
    unittest.main()
