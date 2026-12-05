"""LLMGateway.chat — multi-turn contents, the fallback chain, honest
failures — exercised against a real local HTTP endpoint speaking the
same wire format as the real Gemini API."""

from __future__ import annotations

import unittest

from lava.config import Config
from lava import llm as llmmod
from lava.llm import LLMGateway, LLMUnavailable
from tests import fake_gemini
from tests.fake_gemini import FakeGemini


def config_for(fake: FakeGemini) -> Config:
    return Config(
        llm_models=("fake-primary", "fake-fallback"),
        llm_temperature=0.02, llm_api_key="test-key",
        llm_api_url=fake.url_template)


class GatewayChatTest(unittest.TestCase):
    def setUp(self):
        self.fake = FakeGemini()
        # the retry backoffs are real behavior, but 1.5s per scripted
        # 503 (and the 429/chain-rescue sleeps) would tax the suite —
        # zero them for these tests only
        self._saved = {name: getattr(llmmod, name)
                       for name in ("_RETRY_BACKOFF_S", "_RATE_BACKOFF_S",
                                    "_CHAIN_RESCUE_S")}
        for name in self._saved:
            setattr(llmmod, name, 0.0)

    def tearDown(self):
        self.fake.close()
        for name, val in self._saved.items():
            setattr(llmmod, name, val)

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

    def test_json_mode_constrains_the_candidate(self):
        # the loop's decision protocol is ONE JSON object, and the
        # observed MALFORMED_RESPONSE deaths are the model garbling
        # exactly that: json_mode=True asks the API to constrain the
        # candidate (responseMimeType), plain chat stays free-form
        self.fake.reply("{}")
        gw = LLMGateway(config_for(self.fake))
        gw.chat([{"role": "user", "text": "hi"}], json_mode=True)
        gen = self.fake.requests[-1]["generationConfig"]
        self.assertEqual(gen.get("responseMimeType"), "application/json")
        self.fake.reply("ok")
        gw.chat([{"role": "user", "text": "hi"}])
        gen = self.fake.requests[-1]["generationConfig"]
        self.assertNotIn("responseMimeType", gen)

    def test_thinking_cap_is_sent_when_configured(self):
        self.fake.reply("ok")
        cfg = config_for(self.fake)
        cfg.llm_thinking_budget = 512
        gw = LLMGateway(cfg)
        gw.chat([{"role": "user", "text": "hi"}])
        gen = self.fake.requests[-1]["generationConfig"]
        self.assertEqual(gen.get("thinkingConfig"), {"thinkingBudget": 512})

    def test_thinking_cap_absent_when_unset(self):
        self.fake.reply("ok")
        gw = LLMGateway(config_for(self.fake))
        gw.chat([{"role": "user", "text": "hi"}])
        self.assertNotIn("thinkingConfig",
                         self.fake.requests[-1]["generationConfig"])

    def test_400_downgrades_to_a_plain_retry(self):
        # a model that rejects the optional generation fields (HTTP 400)
        # is retried WITHOUT them — kept in the chain, not dropped
        self.fake.replies.put(fake_gemini.ScriptedHTTPError(400))
        self.fake.reply("plain ok")
        cfg = config_for(self.fake)
        cfg.llm_thinking_budget = 512
        gw = LLMGateway(cfg)
        out = gw.chat([{"role": "user", "text": "hi"}], json_mode=True)
        self.assertEqual(out, "plain ok")
        self.assertEqual(gw.last_model, "fake-primary")
        self.assertEqual(len(self.fake.requests), 2)
        gen = self.fake.requests[-1]["generationConfig"]
        self.assertNotIn("thinkingConfig", gen)
        self.assertNotIn("responseMimeType", gen)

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

    def test_malformed_completion_skips_the_retry(self):
        # a malformed/empty candidate is the model's VERDICT on the
        # prompt, not a hiccup: temperature 0.02 would reproduce the
        # identical garble, so the chain falls to the next model AT ONCE
        # (primary empty once, fallback answers = 2 requests; a retry
        # would make it 3 and only burn latency)
        self.fake.reply("")                        # primary: empty
        self.fake.reply("fallback answer")         # fallback: answers
        gw = LLMGateway(config_for(self.fake))
        out = gw.chat([{"role": "user", "text": "hi"}])
        self.assertEqual(out, "fallback answer")
        self.assertEqual(gw.last_model, "fake-fallback")
        self.assertEqual(len(self.fake.requests), 2)

    def test_malformed_completion_gets_one_plain_retry(self):
        # a garbled candidate on a request that CARRIED the optional
        # fields (json mode, the thinking cap) gets ONE perturbed retry
        # with them dropped — a different ask, not the identical repeat
        # temperature 0.02 would reproduce
        self.fake.reply("")                        # primary: garbled
        self.fake.reply("recovered")               # primary plain: answers
        cfg = config_for(self.fake)
        cfg.llm_thinking_budget = 512
        gw = LLMGateway(cfg)
        out = gw.chat([{"role": "user", "text": "hi"}], json_mode=True)
        self.assertEqual(out, "recovered")
        self.assertEqual(gw.last_model, "fake-primary")
        self.assertEqual(len(self.fake.requests), 2)
        plain = self.fake.requests[-1]["generationConfig"]
        self.assertNotIn("responseMimeType", plain)
        self.assertNotIn("thinkingConfig", plain)

    def test_malformed_plain_retry_still_bad_falls_back(self):
        # the plain retry is ONE attempt, not a second chain: primary
        # garbles twice (the second plain), the fallback answers — and
        # the perturbation is PER MODEL, so the fallback's own first
        # request carries the optional fields again
        self.fake.reply("")                        # primary: garbled
        self.fake.reply("")                        # primary plain: garbled
        self.fake.reply("fallback answer")         # fallback: answers
        cfg = config_for(self.fake)
        cfg.llm_thinking_budget = 512
        gw = LLMGateway(cfg)
        out = gw.chat([{"role": "user", "text": "hi"}], json_mode=True)
        self.assertEqual(out, "fallback answer")
        self.assertEqual(gw.last_model, "fake-fallback")
        self.assertEqual(len(self.fake.requests), 3)
        second = self.fake.requests[1]["generationConfig"]
        self.assertNotIn("responseMimeType", second)
        self.assertNotIn("thinkingConfig", second)
        third = self.fake.requests[2]["generationConfig"]
        self.assertEqual(third.get("responseMimeType"), "application/json")
        self.assertEqual(third.get("thinkingConfig"),
                         {"thinkingBudget": 512})

    def test_429_gets_the_rate_backoff_then_falls_back(self):
        # 429 is a per-minute quota: each model gets its one retry (at
        # the longer rate backoff), then the chain moves on
        self.fake.replies.put(fake_gemini.ScriptedHTTPError(429))
        self.fake.replies.put(fake_gemini.ScriptedHTTPError(429))
        self.fake.reply("fallback after 429")
        gw = LLMGateway(config_for(self.fake))
        out = gw.chat([{"role": "user", "text": "hi"}])
        self.assertEqual(out, "fallback after 429")
        self.assertEqual(gw.last_model, "fake-fallback")
        self.assertEqual(len(self.fake.requests), 3)

    def test_rescue_pass_gives_a_transient_death_a_second_chance(self):
        # every model failed on TRANSIENT errors: one whole-chain pass
        # after the rescue sleep, then give up — the observed turn-killer
        # (primary malformed + the rest rate-limited) recovers here
        for _ in range(4):                    # m1 x2, m2 x2 — all 503
            self.fake.replies.put(RuntimeError("down"))
        self.fake.reply("rescued")
        cfg = Config(llm_models=("m1", "m2"), llm_temperature=0.02,
                     llm_api_key="k", llm_api_url=self.fake.url_template)
        gw = LLMGateway(cfg)
        out = gw.chat([{"role": "user", "text": "hi"}])
        self.assertEqual(out, "rescued")
        self.assertEqual(gw.last_model, "m1")
        self.assertEqual(len(self.fake.requests), 5)

    def test_no_rescue_when_failures_are_decisive(self):
        # 400 is NOT transient: one attempt per model, no second pass —
        # the chain's answer is NO, and more passes would just repeat it
        self.fake.replies.put(fake_gemini.ScriptedHTTPError(400))
        self.fake.replies.put(fake_gemini.ScriptedHTTPError(400))
        cfg = Config(llm_models=("m1", "m2"), llm_temperature=0.02,
                     llm_api_key="k", llm_api_url=self.fake.url_template)
        gw = LLMGateway(cfg)
        with self.assertRaises(LLMUnavailable):
            gw.chat([{"role": "user", "text": "hi"}])
        self.assertEqual(len(self.fake.requests), 2)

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
        # the popped vars are RESTORED after: a checkout's real .env with
        # live keys must not leak into later tests once LAVA_DOTENV=off
        # (or any explicit file) is deleted from the environment here
        saved = {var: os.environ.get(var) for var in (
            "LAVA_LLM_MODELS", "LAVA_LLM_PRIMARY_MODEL",
            "LAVA_LLM_FALLBACK_MODEL", "LAVA_DOTENV")}
        for var in saved:
            os.environ.pop(var, None)
        os.environ["LAVA_LLM_MODELS"] = " env-a , env-b "
        try:
            cfg = cfgmod.Config.from_env()
        finally:
            for var, old in saved.items():
                if old is None:
                    os.environ.pop(var, None)
                else:
                    os.environ[var] = old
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
