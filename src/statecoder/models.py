from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class OpenAIChatModel:
    model_name: str
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = None
    cost: float = field(init=False, default=0.0)
    n_calls: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.cost = 0.0
        self.n_calls = 0

    def query(self, messages: list[dict[str, str]], **_: Any) -> dict[str, str]:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "OpenAI backend requires the `openai` package. Install it first, "
                "or use the deterministic backend for scripted runs."
            ) from exc

        client_kwargs: dict[str, Any] = {}
        if self.api_key:
            client_kwargs['api_key'] = self.api_key
        if self.base_url:
            client_kwargs['base_url'] = self.base_url
        client = OpenAI(**client_kwargs)

        request: dict[str, Any] = {
            'model': self.model_name,
            'messages': [{'role': item['role'], 'content': item['content']} for item in messages],
        }
        if self.max_tokens is not None:
            request['max_tokens'] = self.max_tokens
        if self.temperature is not None:
            request['temperature'] = self.temperature

        response = client.chat.completions.create(**request)
        self.n_calls += 1
        content = response.choices[0].message.content or ''
        return {'content': content}

    def get_template_vars(self) -> dict[str, Any]:
        return {'model_name': self.model_name}


def load_deterministic_outputs(path: str | Path) -> list[str]:
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(payload, list) and all(isinstance(item, str) for item in payload):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get('outputs'), list):
        outputs = payload['outputs']
        if all(isinstance(item, str) for item in outputs):
            return outputs
    raise ValueError("Deterministic outputs file must be a JSON string list or {'outputs': [...]} object.")
