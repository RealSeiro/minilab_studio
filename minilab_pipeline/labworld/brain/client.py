"""OpenAI-compatible Multi-LoRA BrainClient (Colab vLLM -> llama.cpp -> Rule/Planner Fallback)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional


class BrainClient:
    """Routes chat/tool calls to LoRA[chat_tools] and hypothesis proposals to LoRA[proposer_rl]."""

    def __init__(
        self,
        vllm_endpoint: Optional[str] = None,
        llama_cpp_endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
        base_model: str = "Qwen/Qwen3.5-4B",
        timeout_sec: float = 25.0,
    ) -> None:
        self.vllm_endpoint = (vllm_endpoint if vllm_endpoint is not None else os.environ.get("BRAIN_ENDPOINT", "")).strip().rstrip("/")
        self.llama_cpp_endpoint = (llama_cpp_endpoint if llama_cpp_endpoint is not None else os.environ.get("LLAMA_CPP_ENDPOINT", "")).strip().rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("BRAIN_API_KEY", "EMPTY")
        self.base_model = base_model
        self.timeout_sec = timeout_sec
        self.last_backend_used: str = "fallback"
        self.last_error: Optional[str] = None

    def get_status(self) -> Dict[str, Any]:
        mode = "vllm_multilora" if self.vllm_endpoint else ("llama_cpp" if self.llama_cpp_endpoint else "fallback_local")
        return {
            "mode": mode,
            "vllm_endpoint_configured": bool(self.vllm_endpoint),
            "llama_cpp_configured": bool(self.llama_cpp_endpoint),
            "last_backend_used": self.last_backend_used,
            "last_error": self.last_error,
        }

    def is_llm_available(self) -> bool:
        return bool(self.vllm_endpoint or self.llama_cpp_endpoint)

    def _post_json(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key or 'EMPTY'}",
        }
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        adapter: str = "chat_tools",
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        max_tokens: int = 768,
    ) -> Optional[Dict[str, Any]]:
        """Call vLLM (--enable-lora) then llama.cpp; return None on fallback so caller uses local parser."""
        endpoints = []
        if self.vllm_endpoint:
            # vLLM serves registered LoRA adapters by adapter name as `model`
            endpoints.append(("vllm_multilora", self.vllm_endpoint, adapter))
        if self.llama_cpp_endpoint:
            endpoints.append(("llama_cpp", self.llama_cpp_endpoint, self.base_model))

        for backend_name, base_url, model_name in endpoints:
            url = f"{base_url}/v1/chat/completions" if not base_url.endswith("/v1") else f"{base_url}/chat/completions"
            payload: Dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if backend_name == "vllm_multilora":
                # Disable <think> for chat_tools so hermes tool parser stays clean; enable <think> for proposer_rl
                payload["chat_template_kwargs"] = {"enable_thinking": adapter == "proposer_rl"}
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"
            try:
                res = self._post_json(url, payload)
                self.last_backend_used = backend_name
                self.last_error = None
                choice = (res.get("choices") or [{}])[0]
                return choice.get("message", {})
            except Exception as exc:
                self.last_error = f"{backend_name}: {type(exc).__name__}: {exc}"
                continue

        self.last_backend_used = "fallback_local"
        return None

    def simple_json_completion(self, system_prompt: str, user_prompt: str) -> Optional[Dict[str, Any]]:
        msg = self.chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            adapter="chat_tools",
            temperature=0.1,
            max_tokens=768,
        )
        if not msg or not msg.get("content"):
            return None
        text = str(msg["content"]).strip()
        try:
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                return json.loads(text[start : end + 1])
        except Exception:
            return None
        return None

    def propose_with_adapter(
        self,
        prompt_messages: List[Dict[str, str]],
        temperature: float = 0.6,
        max_tokens: int = 512,
    ) -> Optional[str]:
        """Invoke LoRA[proposer_rl] adapter specifically for hypothesis generation."""
        msg = self.chat_completion(
            messages=prompt_messages,
            adapter="proposer_rl",
            tools=None,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if not msg:
            return None
        return str(msg.get("content") or "")
