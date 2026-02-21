# src/agent/llm_wrapper.py
# Thin wrapper over LangChain chat models. Supports ollama, Google, HuggingFace,
# OpenAI, Anthropic, and LM Studio backends through a single interface.

import logging
import os
from typing import Tuple, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt Templates
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert HDFS operations engineer. "
    "You analyze log data and identify root causes with precision. "
    "You only make claims supported by cited evidence spans. "
    "You never hallucinate or invent information not present in the provided context."
)

ROOT_CAUSE_PROMPT = """\
## Retrieved Log Context (Evidence Pack)
The spans below are indexed as [S0], [S1], [S2], ... Use ONLY these span IDs
when citing evidence. Do NOT invent span IDs that are not in this list.

{context}

## Knowledge Graph Context
{kg_context}

## Query
{query}

## Instructions
- Identify the root cause based STRICTLY on the evidence spans above.
- Every factual claim MUST be followed by the [Sx] span ID that supports it.
  Example: "The DataNode failed to write the block [S3] due to an IOException [S7]."
- If no span supports a claim, omit the claim entirely. Do not hallucinate.
- Format your response as:
  1) Root Cause: <claim [Sx]>
  2) Supporting Evidence: <list each line of evidence with its [Sx] citation>
  3) Recommended Resolution: <action [Sx]>
"""

CONSISTENCY_PROMPT = """\
## Evidence Spans
{context}

## Query
{query}

Provide a concise root cause analysis. Cite each claim with its [Sx] span ID.
If the evidence is insufficient, say so and do not guess.
"""


# ---------------------------------------------------------------------------
# Backend factories — one per provider
# ---------------------------------------------------------------------------

def _build_ollama(model: str, temperature: float, **kwargs) -> BaseChatModel:
    # Use the OpenAI-compatible endpoint to avoid langchain_ollama version quirks.
    from langchain_openai import ChatOpenAI
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    base_url = base_url.rstrip("/") + "/v1"
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        base_url=base_url,
        api_key="ollama",
        **kwargs,
    )


def _build_google(model: str, temperature: float, **kwargs) -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI
    api_key = os.environ.get("GOOGLE_API_KEY") or kwargs.pop("api_key", None)
    if not api_key:
        raise EnvironmentError("GOOGLE_API_KEY not set.")
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        google_api_key=api_key,
        **kwargs,
    )


def _build_huggingface(model: str, temperature: float, **kwargs) -> BaseChatModel:
    from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
    from transformers import AutoTokenizer, pipeline as hf_pipeline

    logger.info(f"Loading HuggingFace model: {model} (this may take a while)")
    tokenizer = AutoTokenizer.from_pretrained(model)
    pipe = hf_pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=kwargs.pop("max_tokens", 512),
        temperature=temperature,
        do_sample=temperature > 0,
        device_map="auto",
        trust_remote_code=True,
    )
    hf_llm = HuggingFacePipeline(pipeline=pipe)
    return ChatHuggingFace(llm=hf_llm)


def _build_openai(model: str, temperature: float, **kwargs) -> BaseChatModel:
    from langchain_openai import ChatOpenAI
    api_key = os.environ.get("OPENAI_API_KEY") or kwargs.pop("api_key", None)
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=api_key,
        **kwargs,
    )


def _build_anthropic(model: str, temperature: float, **kwargs) -> BaseChatModel:
    from langchain_anthropic import ChatAnthropic
    api_key = os.environ.get("ANTHROPIC_API_KEY") or kwargs.pop("api_key", None)
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY not set.")
    return ChatAnthropic(
        model=model,
        temperature=temperature,
        api_key=api_key,
        **kwargs,
    )


def _build_lmstudio(model: str, temperature: float, **kwargs) -> BaseChatModel:
    """LM Studio local server — start via the GUI Local Server tab."""
    from langchain_openai import ChatOpenAI
    base_url = os.environ.get("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        base_url=base_url,
        api_key="lm-studio",
        **kwargs,
    )


_BUILDERS = {
    "ollama":      _build_ollama,
    "google":      _build_google,
    "gemini":      _build_google,      # alias
    "huggingface": _build_huggingface,
    "hf":          _build_huggingface, # alias
    "openai":      _build_openai,
    "anthropic":   _build_anthropic,
    "claude":      _build_anthropic,   # alias
    "lmstudio":    _build_lmstudio,
}

PROVIDER_DEFAULT_MODELS = {
    "ollama":      "mistral",
    "google":      "gemini-1.5-flash",
    "gemini":      "gemini-1.5-flash",
    "huggingface": "mistralai/Mistral-7B-Instruct-v0.2",
    "hf":          "mistralai/Mistral-7B-Instruct-v0.2",
    "openai":      "gpt-4o-mini",
    "anthropic":   "claude-3-5-haiku-20241022",
    "claude":      "claude-3-5-haiku-20241022",
    "lmstudio":    "local-model",
}


# ---------------------------------------------------------------------------
# SafeOpsLLM — unified interface
# ---------------------------------------------------------------------------

class SafeOpsLLM:
    """
    Unified LLM interface. Exposes reason(), reason_for_consistency(),
    and self_consistency_pair() across all supported providers.

    Providers: ollama | google | huggingface | openai | anthropic | lmstudio
    Environment: GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY
                 OLLAMA_BASE_URL (default http://localhost:11434)
                 LMSTUDIO_BASE_URL (default http://localhost:1234/v1)
    """

    def __init__(
        self,
        provider: str = "ollama",
        model: Optional[str] = None,
        temperature_reason: float = 0.3,
        temperature_consistency: float = 0.7,
        **kwargs,
    ):
        provider = provider.lower()
        if provider not in _BUILDERS:
            raise ValueError(
                f"Unknown provider: {provider!r}. "
                f"Available: {sorted(_BUILDERS.keys())}"
            )

        resolved_model = model or PROVIDER_DEFAULT_MODELS.get(provider, "default")
        self.provider = provider
        self.model = resolved_model
        self.temp_reason = temperature_reason
        self.temp_consistency = temperature_consistency

        logger.info(f"Initialising LLM: provider={provider}, model={resolved_model}")
        builder = _BUILDERS[provider]

        # two instances at different temps (some backends bind temp at construction)
        self._llm_reason: BaseChatModel = builder(
            resolved_model, temperature_reason, **kwargs
        )
        self._llm_consistency: BaseChatModel = builder(
            resolved_model, temperature_consistency, **kwargs
        )

    def _invoke(self, llm: BaseChatModel, user_content: str) -> str:
        """Call the LangChain chat model with system + user messages."""
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_content),
        ]
        try:
            response = llm.invoke(messages)
            return response.content.strip()
        except Exception as e:
            logger.error(f"LLM invoke failed ({self.provider}/{self.model}): {e}")
            return f"[LLM ERROR: {e}]"

    def reason(
        self,
        query: str,
        context: str,
        kg_context: str = "",
        temperature: Optional[float] = None,
    ) -> str:
        """Primary response at low temperature, forces [Sx] span citations."""
        content = ROOT_CAUSE_PROMPT.format(
            context=context or "No log context retrieved.",
            kg_context=kg_context or "No KG context available.",
            query=query,
        )
        llm = self._llm_reason if temperature is None else self._rebind(temperature)
        return self._invoke(llm, content)

    def reason_for_consistency(
        self,
        query: str,
        context: str,
        temperature: Optional[float] = None,
    ) -> str:
        """Second sample at higher temperature for self-consistency scoring."""
        content = CONSISTENCY_PROMPT.format(
            context=context or "No log context retrieved.",
            query=query,
        )
        llm = self._llm_consistency if temperature is None else self._rebind(temperature)
        return self._invoke(llm, content)

    def self_consistency_pair(
        self,
        query: str,
        context: str,
        temp_primary: Optional[float] = None,
        temp_secondary: Optional[float] = None,
    ) -> Tuple[str, str]:
        """Returns (primary_response, secondary_response)."""
        r1 = self.reason(query, context, temperature=temp_primary)
        r2 = self.reason_for_consistency(query, context, temperature=temp_secondary)
        return r1, r2

    def _rebind(self, temperature: float) -> BaseChatModel:
        try:
            return self._llm_reason.bind(temperature=temperature)
        except Exception:
            return self._llm_reason