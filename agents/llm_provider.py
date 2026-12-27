import asyncio
import base64
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx
import pymupdf
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from config import config


class BaseLLMProvider(ABC):
    """Generic LLM invocation interface for all agents in the system."""

    @abstractmethod
    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[BaseModel] | None = None,
        pdf_paths: list[str] | None = None,
        temperature: float = 0.0,
    ) -> str:
        """Sends a request to the model and returns the raw text (or JSON) response."""
        pass

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Returns one embedding vector per input text (used for semantic similarity)."""
        pass


def _call_with_retry(fn, *args, max_retries: int = 6):
    """Retries Gemini calls on rate limits (429) and temporary overload (503), waiting as long as the API asks."""
    for attempt in range(max_retries + 1):
        try:
            return fn(*args)
        except errors.APIError as e:
            if e.code not in (429, 503) or attempt == max_retries:
                raise
            match = re.search(r"retry in ([\d.]+)\s*s", str(e))
            delay = min(float(match.group(1)) + 1 if match else 10 * (attempt + 1), 65)
            print(f"[LLM] Gemini {e.code} ({'rate limit' if e.code == 429 else 'overloaded'}), retrying in {delay:.0f}s...")
            time.sleep(delay)


class GeminiLLMProvider(BaseLLMProvider):
    EMBED_BATCH_SIZE = 100
    MIME_TYPES = {
        ".pdf": "application/pdf",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".txt": "text/plain",
    }

    def __init__(self, api_key: str, model_name: str, embedding_model: str):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing!")
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.embedding_model = embedding_model

    def _call_gemini_sync(self, system_prompt: str, contents: list[Any], response_schema: type[BaseModel] | None, temperature: float) -> str:
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
        }
        if response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = response_schema

        response = _call_with_retry(
            lambda: self.client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=types.GenerateContentConfig(**config_kwargs),
            )
        )
        return response.text

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[BaseModel] | None = None,
        pdf_paths: list[str] | None = None,
        temperature: float = 0.1,
    ) -> str:
        contents: list[Any] = [user_prompt]

        for pdf_str in pdf_paths or []:
            pdf_path = Path(pdf_str)
            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF file not found: {pdf_path}")

            mime_type = self.MIME_TYPES.get(pdf_path.suffix.lower())
            if mime_type is None:
                raise ValueError(f"Unsupported material format: {pdf_path.name}")

            contents.append(f"--- Attached file: {pdf_path.name} ---")
            contents.append(
                types.Part.from_bytes(
                    data=pdf_path.read_bytes(),
                    mime_type=mime_type,
                )
            )

        return await asyncio.to_thread(
            self._call_gemini_sync,
            system_prompt,
            contents,
            response_schema,
            temperature,
        )

    def _embed_gemini_sync(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.EMBED_BATCH_SIZE):
            batch = texts[start : start + self.EMBED_BATCH_SIZE]
            response = _call_with_retry(
                lambda: self.client.models.embed_content(
                    model=self.embedding_model,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY"),
                )
            )
            vectors.extend(list(e.values) for e in response.embeddings)
        return vectors

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._embed_gemini_sync, texts)


class OllamaLLMProvider(BaseLLMProvider):
    def __init__(self, base_url: str, model_name: str, num_ctx: int, embedding_model: str):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.num_ctx = num_ctx
        self.embedding_model = embedding_model

    def _attach_pdfs_to_prompt(self, user_prompt: str, pdf_paths: list[str]) -> dict[str, Any]:
        """Technical adapter: converts PDFs into text or page images for the Ollama API."""
        text_blocks: list[str] = [user_prompt]
        page_images: list[str] = []

        for pdf_str in pdf_paths:
            pdf_path = Path(pdf_str)
            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF file not found: {pdf_path}")

            extracted_pages: list[str] = []
            with pymupdf.open(pdf_path) as doc:
                pages_data = [
                    (page_num, page, page.get_text("text").strip(), len(page.get_images(full=True)) > 0)
                    for page_num, page in enumerate(doc, start=1)
                ]

                doc_has_images = any(has_img or len(txt) < 20 for _, _, txt, has_img in pages_data)

                for page_num, page, text, _ in pages_data:
                    if doc_has_images:
                        pix = page.get_pixmap(dpi=120)
                        page_images.append(base64.b64encode(pix.tobytes("png")).decode("utf-8"))
                        extracted_pages.append(
                            f"[Page {page_num} -> Image #{len(page_images)}]: Read all questions and answers from attached image #{len(page_images)}."
                        )
                    else:
                        extracted_pages.append(f"[Page {page_num} text]:\n{text}")

            text_blocks.append(f"--- Attached PDF: {pdf_path.name} ---\n" + "\n\n".join(extracted_pages))

        msg: dict[str, Any] = {"role": "user", "content": "\n\n".join(text_blocks)}
        if page_images:
            msg["images"] = page_images
        return msg

    def _call_ollama_sync(self, messages: list[dict[str, Any]], response_schema: type[BaseModel] | None, temperature: float) -> str:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "keep_alive": "15m",
            "options": {
                "temperature": temperature,
                "num_ctx": self.num_ctx,
                "num_predict": 4096,
            },
        }
        if response_schema is not None:
            payload["format"] = response_schema.model_json_schema()

        with httpx.Client(timeout=540.0) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            return resp.json()["message"]["content"]

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[BaseModel] | None = None,
        pdf_paths: list[str] | None = None,
        temperature: float = 0.0,
    ) -> str:
        if pdf_paths:
            user_msg = await asyncio.to_thread(self._attach_pdfs_to_prompt, user_prompt, pdf_paths)
        else:
            user_msg = {"role": "user", "content": user_prompt}

        messages = [
            {"role": "system", "content": system_prompt},
            user_msg,
        ]
        return await asyncio.to_thread(
            self._call_ollama_sync,
            messages,
            response_schema,
            temperature,
        )

    def _embed_ollama_sync(self, texts: list[str]) -> list[list[float]]:
        payload = {"model": self.embedding_model, "input": texts, "keep_alive": "15m"}
        with httpx.Client(timeout=540.0) as client:
            resp = client.post(f"{self.base_url}/api/embed", json=payload)
            resp.raise_for_status()
            return resp.json()["embeddings"]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._embed_ollama_sync, texts)

def get_llm_provider() -> BaseLLMProvider:
    provider = config.LLM_PROVIDER.lower()
    if provider == "gemini":
        return GeminiLLMProvider(
            api_key=config.GEMINI_API_KEY,
            model_name=config.GEMINI_MODEL,
            embedding_model=config.GEMINI_EMBEDDING_MODEL,
        )
    elif provider == "ollama":
        return OllamaLLMProvider(
            base_url=config.OLLAMA_BASE_URL,
            model_name=config.OLLAMA_MODEL,
            num_ctx=config.OLLAMA_NUM_CTX,
            embedding_model=config.OLLAMA_EMBEDDING_MODEL,
        )
    raise ValueError(f"Unsupported LLM provider: {provider}")
