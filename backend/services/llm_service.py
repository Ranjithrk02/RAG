import os
import httpx
import openai

class LLMService:
    """Wrapper for LLM calls supporting OpenAI SDK (including NVIDIA hosted models) or raw HTTP.

    It reads the following environment variables:
    - ``OPENAI_API_KEY`` (or ``NVIDIA_API_KEY``) – the API key for authentication.
    - ``OPENAI_API_BASE`` – base URL for the API. Defaults to NVIDIA integration endpoint if not set.
    - ``LLM_MODEL`` – default model name to use when not explicitly provided.
    """

    def __init__(self):
        # Prefer the generic OPENAI key name; the user may set either.
        self.api_key = os.getenv('OPENAI_API_KEY') or os.getenv('NVIDIA_API_KEY')
        # Default to NVIDIA's integration endpoint; fallback to OpenAI if overridden.
        self.base_url = os.getenv('OPENAI_API_BASE', 'https://integrate.api.nvidia.com/v1')
        self.default_model = os.getenv('LLM_MODEL', 'nvidia/nemotron-mini-4b-instruct')
        # If we have a key we can use the OpenAI client which also works with NVIDIA endpoints.
        self.use_client = bool(self.api_key)
        if self.use_client:
            self.client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url)
        else:
            self.client = None

    def chat_completion(self, *, messages, model=None, max_tokens=1024, temperature=0.7):
        """Generate a chat completion.

        Parameters
        ----------
        messages: List[Dict[str, str]]
            List of message dicts with ``role`` and ``content`` keys.
        model: str, optional
            Model name to use. Falls back to ``self.default_model``.
        max_tokens: int, optional
            Maximum tokens for the response.
        temperature: float, optional
            Sampling temperature.

        Returns
        -------
        str
            The generated response text.
        """
        model = model or self.default_model
        if self.use_client:
            # The OpenAI SDK returns a structured object.
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            # Normalise to a plain string for callers, safeguarding against None
            content = response.choices[0].message.content
            return content if content is not None else ""
        else:
            # Fallback to a raw HTTP POST – useful for environments without the SDK.
            url = f"{self.base_url.rstrip('/')}/chat/completions"
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            payload = {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            resp = httpx.post(url, json=payload, headers=headers, timeout=120.0)
            resp.raise_for_status()
            data = resp.json()
            # The JSON schema matches the OpenAI SDK response.
            return data["choices"][0]["message"]["content"]
