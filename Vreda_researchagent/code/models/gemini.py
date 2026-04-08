import os
import time
from typing import Dict, List, Sequence

from google import genai
from google.genai import types


class GeminiClient:
    def __init__(
        self,
        model: str = 'gemini-2.5-flash',
        fallback_models: Sequence[str] | None = None,
    ) -> None:
        self.models = [model, *(fallback_models or [])]
        self._client = None  # lazy-init on first call

    def _get_client(self) -> genai.Client:
        if self._client is None:
            api_key = os.getenv('GEMINI_API_KEY')
            if not api_key:
                raise ValueError(
                    "GEMINI_API_KEY environment variable not set. "
                    "Get a key at https://aistudio.google.com/apikey"
                )
            self._client = genai.Client(api_key=api_key)
        return self._client

    def call(self, messages: List[Dict[str, str]], max_retries: int = 3) -> str:
        # Split system instruction from conversation turns
        system_instruction = None
        contents = []
        for msg in messages:
            role = msg['role']
            content = msg['content']
            if role == 'system':
                system_instruction = content
            else:
                # Gemini uses 'model' instead of 'assistant'
                gemini_role = 'model' if role == 'assistant' else 'user'
                contents.append(
                    types.Content(
                        role=gemini_role,
                        parts=[types.Part(text=content)]
                    )
                )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            max_output_tokens=4000,
            temperature=0.7,
        )

        errors = []

        for model in self.models:
            attempt = 0
            while True:
                try:
                    response = self._get_client().models.generate_content(
                        model=model,
                        contents=contents,
                        config=config,
                    )
                    return response.text.strip()
                except Exception as e:
                    attempt += 1
                    if attempt > max_retries:
                        errors.append(f"{model}: {e}")
                        break

                    # Exponential backoff: 4s, 16s, 64s ...
                    sleep_s = 4 ** attempt
                    time.sleep(sleep_s)

        return " ; ".join(errors)
