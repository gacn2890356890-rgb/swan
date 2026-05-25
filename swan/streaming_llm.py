"""
=============================================================================
Streaming LLM Client — Pure API Mode
Token-level streaming with KV-cache awareness for embodied reasoning chains
=============================================================================
"""

import json
import time
import asyncio
import aiohttp
from typing import AsyncGenerator, Optional, Dict, Any, List
from dataclasses import dataclass
from config.agent_config import APIConfig

@dataclass
class StreamToken:
    """Single streaming token with metadata."""
    text: str
    token_id: int
    finish_reason: Optional[str] = None
    usage: Optional[Dict] = None

@dataclass
class LLMResponse:
    """Complete LLM response after streaming."""
    content: str
    tokens_generated: int
    total_tokens: int
    latency_ms: float
    finish_reason: str

class StreamingLLM:
    """
    Pure-API streaming LLM client for embodied agent reasoning.

    Features:
    - Token-level streaming via SSE
    - Automatic retry with exponential backoff
    - Rate limit awareness
    - Multi-model routing (fast model for simple queries, primary for planning)
    """

    def __init__(self, config: APIConfig):
        self.config = config
        self._session: Optional[aiohttp.ClientSession] = None
        self._request_times: List[float] = []  # For rate limiting

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._session = aiohttp.ClientSession(
                headers={
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json"
                },
                timeout=aiohttp.ClientTimeout(total=120)
            )
        return self._session

    async def _rate_limit(self):
        """Enforce RPM limit."""
        now = time.time()
        self._request_times = [t for t in self._request_times if now - t < 60]
        if len(self._request_times) >= self.config.max_rpm:
            wait = 60 - (now - self._request_times[0]) + 0.1
            await asyncio.sleep(wait)
        self._request_times.append(time.time())

    async def stream(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None
    ) -> AsyncGenerator[StreamToken, None]:
        """
        Stream tokens from the LLM API.

        Args:
            messages: Chat messages in OpenAI format
            model: Model override
            temperature: Temperature override
            max_tokens: Max tokens override
            stop: Stop sequences

        Yields:
            StreamToken objects as they arrive
        """
        await self._rate_limit()

        payload = {
            "model": model or self.config.primary_model,
            "messages": messages,
            "stream": True,
            "temperature": temperature or self.config.temperature,
            "max_tokens": max_tokens or self.config.max_tokens,
        }
        if stop:
            payload["stop"] = stop

        session = await self._get_session()
        start_time = time.time()

        for attempt in range(3):
            try:
                async with session.post(self.config.endpoint, json=payload) as resp:
                    if resp.status == 429:  # Rate limited
                        await asyncio.sleep(2 ** attempt)
                        continue

                    resp.raise_for_status()

                    token_count = 0
                    buffer = ""
                    async for line in resp.content:
                        line = line.decode('utf-8').strip()
                        if not line or line.startswith(':'):
                            continue
                        if line == 'data: [DONE]':
                            break
                        if line.startswith('data: '):
                            data = json.loads(line[6:])
                            choices = data.get('choices', [])
                            if choices:
                                delta = choices[0].get('delta', {})
                                content = delta.get('content', '')
                                if content:
                                    token_count += 1
                                    buffer += content
                                    yield StreamToken(
                                        text=content,
                                        token_id=token_count,
                                        finish_reason=choices[0].get('finish_reason')
                                    )
                    return
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                if attempt == 2:
                    raise
                await asyncio.sleep(2 ** attempt)

    async def generate(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Complete generation (non-streaming wrapper).

        Returns:
            LLMResponse with full content and metadata
        """
        content_parts = []
        token_count = 0
        finish = "unknown"
        start = time.time()

        async for token in self.stream(messages, model=model, **kwargs):
            content_parts.append(token.text)
            token_count = token.token_id
            if token.finish_reason:
                finish = token.finish_reason
            if token.usage:
                total_tokens = token.usage.get('total_tokens', token_count)

        latency = (time.time() - start) * 1000
        return LLMResponse(
            content=''.join(content_parts),
            tokens_generated=token_count,
            total_tokens=total_tokens if 'total_tokens' in dir() else token_count,
            latency_ms=latency,
            finish_reason=finish
        )

    async def generate_structured(
        self,
        messages: List[Dict[str, str]],
        output_schema: Dict,
        model: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate structured JSON output by constraining the LLM.
        Uses a system prompt trick to enforce JSON format.
        """
        # Add JSON formatting instruction
        schema_str = json.dumps(output_schema, indent=2)
        messages = [
            {
                "role": "system",
                "content": f"You must respond with valid JSON matching this schema:\n{schema_str}\nOutput ONLY the JSON object, no other text."
            },
            *messages
        ]

        response = await self.generate(messages, model=model, **kwargs)

        # Parse JSON from response
        content = response.content.strip()
        # Remove markdown code fences if present
        if content.startswith('```'):
            content = content.split('```')[1]
            if content.startswith('json'):
                content = content[4:]
        content = content.strip()

        return json.loads(content)

    async def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for memory retrieval using bge-m3."""
        session = await self._get_session()
        embed_endpoint = self.config.endpoint.replace('/chat/completions', '/embeddings')

        payload = {
            "model": self.config.embedding_model,
            "input": texts,
        }

        async with session.post(embed_endpoint, json=payload) as resp:
            resp.raise_for_status()
            data = await resp.json()
            return [item['embedding'] for item in data['data']]

    async def close(self):
        """Clean up HTTP session."""
        if self._session:
            await self._session.close()
            self._session = None
