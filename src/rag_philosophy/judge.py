"""The LLM that DeepEval uses as a judge to grade answers.

DeepEval's metrics (Faithfulness, Answer Relevancy, ...) ask an LLM to break answers into
claims and check them against the retrieved passages. By default we use a local Ollama model
so book excerpts never leave the laptop.

LocalJudge only adds think=False: Qwen 3.5 otherwise "thinks" before every JSON verdict,
which roughly triples evaluation time on a 16 GB M1.

ClaudeJudge (RAG_JUDGE=claude-...) is much faster and stricter, but sends the passages and
answers to Anthropic and needs ANTHROPIC_API_KEY. Run it with scripts/eval_claude.sh.

GeminiJudge (RAG_JUDGE=gemini-...) works the same way with Google and a GEMINI_API_KEY from
Google AI Studio. Run it with scripts/eval_gemini.sh.

GroqJudge (RAG_JUDGE=openai/gpt-oss-120b or another groq model id with a '/') uses Groq's free
API and a GROQ_API_KEY from console.groq.com. Run it with scripts/eval_groq.sh.

OpenRouterJudge (RAG_JUDGE_PROVIDER=openrouter, RAG_JUDGE=<OpenRouter model id>) reaches many
models through one OPENROUTER_API_KEY from openrouter.ai. Run it with scripts/eval_openrouter.sh.
"""
import os
import time
from typing import Optional

from deepeval.models import AnthropicModel, DeepEvalBaseLLM, GeminiModel, OllamaModel, OpenRouterModel
from pydantic import BaseModel

# Must run on Ollama's llama.cpp runner: the MLX runner (used by qwen3.5:*) rejects the
# structured-output (JSON schema) requests every DeepEval metric makes, with HTTP 501.
# Override without editing code:  RAG_JUDGE=llama3.1:8b uv run pytest tests/eval
JUDGE_MODEL = os.environ.get("RAG_JUDGE", "qwen3:8b")
JUDGE_TIMEOUT_S = 900

# US$ per million tokens (input, output). DeepEval 4.3.1 has no prices for these models.
CLAUDE_PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}

# DeepEval's Faithfulness counts a claim the passages neither support nor contradict ("idk")
# as faithful. RAG_STRICT_FAITHFULNESS=1 counts it as unfaithful: an answer about the book
# should only say what the passages say. Scores are not comparable across the two settings.
STRICT_FAITHFULNESS = os.environ.get("RAG_STRICT_FAITHFULNESS") == "1"

# Gemini's free tier allows 5 requests per minute per model; raise this on a paid key.
GEMINI_RPM = float(os.environ.get("RAG_JUDGE_RPM", "5"))
GEMINI_RETRIES = 5

# Groq calls are not paced or throttled: the account's rate limits are managed on Groq's side.
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_RETRIES = 5
# Groq answers in seconds, so a call still open after 2 minutes is a dropped connection:
# give up and retry instead of waiting the 15 minutes allowed for the local judge.
GROQ_TIMEOUT_S = 120
GROQ_MAX_TOKENS = 8192  # caps a looping verdict, as num_predict does for the local judge

# OpenRouter model ids look like Groq's ('vendor/model'), so the provider is named explicitly.
JUDGE_PROVIDER = os.environ.get("RAG_JUDGE_PROVIDER", "")
# Reasoning models think before answering, and the thinking counts toward this cap.
OPENROUTER_MAX_TOKENS = 16000
OPENROUTER_TIMEOUT_S = 180  # per attempt; DeepEval's default of 30 s is too short for thinking


class DailyLimitReached(Exception):
    """A free tier's daily quota is used up. The eval tests stop the run instead of letting every
    remaining metric fail with the same error."""


def make_judge() -> DeepEvalBaseLLM:
    """The judge named by RAG_JUDGE: RAG_JUDGE_PROVIDER=openrouter -> OpenRouter, 'claude-...' ->
    Claude, 'gemini-...' -> Gemini, 'vendor/model' -> Groq (Groq's model ids contain a slash,
    Ollama's do not), else Ollama."""
    if JUDGE_PROVIDER == "openrouter":
        return OpenRouterJudge(JUDGE_MODEL)
    if JUDGE_MODEL.startswith("claude-"):
        return ClaudeJudge(JUDGE_MODEL)
    if JUDGE_MODEL.startswith("gemini-"):
        return GeminiJudge(JUDGE_MODEL)
    if "/" in JUDGE_MODEL:
        return GroqJudge(JUDGE_MODEL)
    return LocalJudge(JUDGE_MODEL)


class LocalJudge(OllamaModel):
    def __init__(self, model: str = JUDGE_MODEL):
        super().__init__(model=model, temperature=0)

    def _chat_kwargs(self, prompt: str, schema: Optional[BaseModel]) -> dict:
        return dict(
            model=self.name,
            messages=[{"role": "user", "content": prompt}],
            format=schema.model_json_schema() if schema else None,
            # num_predict caps the verdict length: a real verdict needs a few hundred tokens,
            # but a small judge can loop, repeating JSON until the 8k context is full (~30 min).
            options={"temperature": self.temperature, "num_ctx": 8192, "num_predict": 2048},
            think=False,
        )

    def load_model(self, async_mode: bool = False):
        # A timeout turns an Ollama hang (seen under memory pressure, when it unloads a model
        # mid-request) into an error after 15 minutes instead of a wait that never ends.
        from ollama import AsyncClient, Client

        client_class = AsyncClient if async_mode else Client
        return client_class(host=self.base_url, timeout=JUDGE_TIMEOUT_S)

    def _parse(self, content: str, schema: Optional[BaseModel]):
        return (schema.model_validate_json(content) if schema else content), 0

    def generate(self, prompt: str, schema: Optional[BaseModel] = None, **_):
        response = self.load_model().chat(**self._chat_kwargs(prompt, schema))
        return self._parse(response.message.content, schema)

    async def a_generate(self, prompt: str, schema: Optional[BaseModel] = None, **_):
        response = await self.load_model(async_mode=True).chat(**self._chat_kwargs(prompt, schema))
        return self._parse(response.message.content, schema)

    def get_model_name(self) -> str:
        return f"{self.name} (local judge)"


class ClaudeJudge(AnthropicModel):
    def __init__(self, model: str = "claude-haiku-5-5"):
        if model not in CLAUDE_PRICES:
            raise ValueError(f"No price for {model}; add it to CLAUDE_PRICES in judge.py")
        input_price, output_price = CLAUDE_PRICES[model]
        # No temperature: since 21 Oct 2026 the Claude API rejects it, so scores can vary
        # slightly between runs. Thinking stays on (adaptive); max_tokens leaves room for it.
        super().__init__(
            model=model,
            cost_per_input_token=input_price / 1e6,
            cost_per_output_token=output_price / 1e6,
            generation_kwargs={"max_tokens": 16000, "output_config": {"effort": "medium"}},
        )
        # DeepEval's model registry predates these models: without this it asks for plain
        # text and parses JSON out of it, instead of letting the API enforce the schema.
        self.model_data.supports_structured_outputs = True

    def get_model_name(self) -> str:
        return f"{self.name} (Claude judge)"


class GeminiJudge(GeminiModel):
    def __init__(self, model: str = "gemini-3.6-flash"):
        # Google AI Studio names the key GEMINI_API_KEY; DeepEval only reads GOOGLE_API_KEY.
        # DeepEval knows the prices and schema support of recent Gemini models, and sends no
        # temperature to the ones that reject it.
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        super().__init__(model=model, api_key=api_key)
        self._next_call = 0.0

    def generate(self, prompt: str, schema: Optional[BaseModel] = None, **kwargs):
        # Space calls to stay under the per-minute limit, and wait out the limit (429) or a
        # busy model (503) instead of failing the metric. The eval tests run metrics with
        # async_mode=False, so only this synchronous path is throttled.
        from google.genai.errors import APIError

        for attempt in range(GEMINI_RETRIES + 1):
            time.sleep(max(0.0, self._next_call - time.monotonic()))
            self._next_call = time.monotonic() + 60 / GEMINI_RPM
            try:
                return super().generate(prompt, schema, **kwargs)
            except APIError as e:
                if e.code == 429 and "PerDay" in str(e):
                    raise DailyLimitReached(str(e)) from e  # will not recover by waiting
                if e.code not in (429, 503) or attempt == GEMINI_RETRIES:
                    raise
                delay = 60 if e.code == 429 else 30
                print(f"  (Gemini {e.code} {e.status}: waiting {delay}s, retry {attempt + 1})")
                time.sleep(delay)

    def get_model_name(self) -> str:
        return f"{self.name} (Gemini judge)"


class GroqJudge(DeepEvalBaseLLM):
    """Groq's OpenAI-compatible API. DeepEval has no Groq class (its GrokModel is xAI's Grok)."""

    def __init__(self, model: str = "openai/gpt-oss-120b"):
        super().__init__(model)

    def load_model(self, async_mode: bool = False):
        from openai import OpenAI

        return OpenAI(base_url=GROQ_BASE_URL, api_key=os.environ.get("GROQ_API_KEY"),
                      max_retries=0, timeout=GROQ_TIMEOUT_S)

    def generate(self, prompt: str, schema: Optional[BaseModel] = None, **_):
        from openai import APIConnectionError, InternalServerError

        kwargs = dict(model=self.name, messages=[{"role": "user", "content": prompt}],
                      temperature=0, max_completion_tokens=GROQ_MAX_TOKENS)
        if schema:
            # strict=False: strict mode needs every field required, and DeepEval's schemas
            # have optional ones. The answer is still validated against the schema below.
            kwargs["response_format"] = {"type": "json_schema", "json_schema": {
                "name": schema.__name__, "strict": False, "schema": schema.model_json_schema()}}

        for attempt in range(GROQ_RETRIES + 1):
            try:
                response = self.model.chat.completions.create(**kwargs)
            except (APIConnectionError, InternalServerError) as e:  # timeout, dropped, 5xx
                if attempt == GROQ_RETRIES:
                    raise
                print(f"  (Groq {type(e).__name__}: retry {attempt + 1})")
                continue
            content = response.choices[0].message.content
            return schema.model_validate_json(content) if schema else content

    async def a_generate(self, prompt: str, schema: Optional[BaseModel] = None, **kwargs):
        # The eval tests run metrics with async_mode=False; this only satisfies the interface.
        return self.generate(prompt, schema, **kwargs)

    def get_model_name(self) -> str:
        return f"{self.name} (Groq judge)"


class OpenRouterJudge(OpenRouterModel):
    """DeepEval's OpenRouter gateway: it already handles structured output, retries and cost
    (OpenRouter reports each call's price). This only sets the routing and limits."""

    def __init__(self, model: str = "qwen/qwen3.8-27b-20260814"):
        self._async_clients = []
        super().__init__(
            model=model,
            api_key=os.environ.get("OPENROUTER_API_KEY"),
            temperature=0,
            timeout=OPENROUTER_TIMEOUT_S,
            generation_kwargs={
                "max_tokens": OPENROUTER_MAX_TOKENS,
                # One model is served by many providers: use only those that honour the JSON
                # schema, and only those that do not store or train on the prompts.
                # Low effort keeps thinking to ~20% of max_tokens. Unbounded, it timed out
                # (Hume, Kant) or used the whole budget and returned no answer (Thales).
                "extra_body": {
                    "provider": {"require_parameters": True, "data_collection": "deny"},
                    "reasoning": {"effort": "low"},
                },
            },
        )

    def load_model(self, async_mode: bool = False):
        client = super().load_model(async_mode)
        if async_mode:
            self._async_clients.append(client)
        return client

    def _generate(self, prompt: str, schema: Optional[BaseModel] = None, audio=None):
        # DeepEval runs each call in a new event loop with a new async client and never closes
        # the client, whose cleanup then fails on the closed loop ("Event loop is closed", once
        # per call). Close it while the loop is still running.
        from deepeval.models.llms.utils import safe_asyncio_run

        async def call_and_close():
            try:
                return await self._a_generate(prompt, schema, audio)
            finally:
                while self._async_clients:
                    await self._async_clients.pop().close()

        return safe_asyncio_run(call_and_close())

    def get_model_name(self) -> str:
        return f"{self.name} (OpenRouter judge)"
