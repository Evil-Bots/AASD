import asyncio
import base64
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx
import pymupdf
from google import genai
from google.genai import types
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


class GeminiLLMProvider(BaseLLMProvider):
    def __init__(self, api_key: str, model_name: str):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing!")
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def _call_gemini_sync(
        self,
        system_prompt: str,
        contents: list[Any],
        response_schema: type[BaseModel] | None,
        temperature: float,
    ) -> str:
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
        }
        if response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = response_schema

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=types.GenerateContentConfig(**config_kwargs),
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

            contents.append(f"--- Attached PDF: {pdf_path.name} ---")
            contents.append(
                types.Part.from_bytes(
                    data=pdf_path.read_bytes(),
                    mime_type="application/pdf",
                )
            )

        return await asyncio.to_thread(
            self._call_gemini_sync,
            system_prompt,
            contents,
            response_schema,
            temperature,
        )


class OllamaLLMProvider(BaseLLMProvider):
    def __init__(self, base_url: str, model_name: str, num_ctx: int):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.num_ctx = num_ctx

    def _ocr_page_sync(self, client: httpx.Client, img_b64: str) -> str:
        """Performs pure verbatim OCR on a single rendered PDF page without JSON schema constraints."""
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Transcribe ALL text visible on this document page verbatim in its original language. "
                        "Include every question number, point value (e.g. [2 pkt], (1.5p)), question text, "
                        "answer options (A, B, C, D), and answer. Do not skip or summarize anything."
                    ),
                    "images": [img_b64],
                }
            ],
            "stream": False,
            "keep_alive": "15m",
            "options": {
                "temperature": 0.0,
                "num_ctx": self.num_ctx,
            },
        }
        resp = client.post(f"{self.base_url}/api/chat", json=payload)
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()

    def _extract_pdfs_to_text_sync(self, user_prompt: str, pdf_paths: list[str]) -> str:
        """Technical adapter: converts PDFs into ordered page text (using OCR for pages with images)."""
        text_blocks: list[str] = [user_prompt]

        with httpx.Client(timeout=540.0) as client:
            for pdf_str in pdf_paths:
                pdf_path = Path(pdf_str)
                if not pdf_path.exists():
                    raise FileNotFoundError(f"PDF file not found: {pdf_path}")

                extracted_pages: list[str] = []
                with pymupdf.open(pdf_path) as doc:
                    for page_num, page in enumerate(doc, start=1):
                        text = page.get_text("text").strip()
                        has_images = len(page.get_images(full=True)) > 0

                        if has_images or len(text) < 20:
                            pix = page.get_pixmap(dpi=150)
                            img_b64 = base64.b64encode(pix.tobytes("png")).decode("utf-8")
                            page_content = self._ocr_page_sync(client, img_b64)
                        else:
                            page_content = text

                        extracted_pages.append(f"[Page {page_num}]:\n{page_content}")

                text_blocks.append(f"--- Attached PDF: {pdf_path.name} ---\n" + "\n\n".join(extracted_pages))

        return "\n\n".join(text_blocks)

    def _call_ollama_sync(
        self,
        messages: list[dict[str, Any]],
        response_schema: type[BaseModel] | None,
        temperature: float,
    ) -> str:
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
            full_prompt = await asyncio.to_thread(self._extract_pdfs_to_text_sync, user_prompt, pdf_paths)
        else:
            full_prompt = user_prompt

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": full_prompt},
        ]
        return await asyncio.to_thread(
            self._call_ollama_sync,
            messages,
            response_schema,
            temperature,
        )


def get_llm_provider() -> BaseLLMProvider:
    provider = config.LLM_PROVIDER.lower()
    if provider == "gemini":
        return GeminiLLMProvider(api_key=config.GEMINI_API_KEY, model_name=config.GEMINI_MODEL)
    elif provider == "ollama":
        return OllamaLLMProvider(base_url=config.OLLAMA_BASE_URL, model_name=config.OLLAMA_MODEL, num_ctx=config.OLLAMA_NUM_CTX)
    raise ValueError(f"Unsupported LLM provider: {provider}")
