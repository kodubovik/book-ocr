"""LLM adapter."""


class LLMAdapter:
    def generate(self, prompt: str) -> str:
        raise NotImplementedError("LLMAdapter is not yet implemented.")


class OpenAIAdapter(LLMAdapter):
    def __init__(self, api_key: str):
        self.api_key = api_key

    def generate(self, prompt: str) -> str:
        # Real implementation code here (e.g., calls OpenAI client)
        return f"Response from OpenAI for: {prompt}"
