"""
Rate-limit-aware Gemini client — uses the NEW google-genai REST SDK.
- 15 RPM  → enforces 4.1 s minimum between calls
- Disk cache keyed by (model, prompt hash) — same prompt never burns quota twice
- Exponential backoff on 429 / 500
- Robust JSON extraction: strips markdown fences, retries once on parse failure
"""

import os
import time
import json
import hashlib
import re
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
from rich.console import Console

console = Console()

# ── constants ──────────────────────────────────────────────────────────────
MODEL_NAME   = "models/gemma-4-26b-a4b-it"
MIN_INTERVAL = 4.1          # seconds between API calls  (15 RPM = 4 s)
MAX_TOKENS   = 10000

CACHE_DIR = Path(__file__).parent.parent / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

_last_call_time: float = 0.0


# ── helpers ────────────────────────────────────────────────────────────────

def _cache_key(prompt: str, system: str = "") -> str:
    raw = f"{MODEL_NAME}|{system}|{prompt}"
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def _load_cache(key: str) -> Optional[str]:
    p = CACHE_DIR / f"{key}.json"
    if p.exists():
        try:
            return json.loads(p.read_text())["text"]
        except Exception:
            pass
    return None


def _save_cache(key: str, text: str) -> None:
    p = CACHE_DIR / f"{key}.json"
    p.write_text(json.dumps({"text": text}, ensure_ascii=False))


def _extract_json(raw: str) -> str:
    """Strip markdown fences and find the outermost JSON object or array."""
    # Remove ```json ... ``` or ``` ... ```
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).replace("```", "").strip()
    # Find first { or [ and last matching } or ]
    for start_char, end_char in [('{', '}'), ('[', ']')]:
        start = cleaned.find(start_char)
        end   = cleaned.rfind(end_char)
        if start != -1 and end != -1 and end > start:
            candidate = cleaned[start:end + 1]
            try:
                json.loads(candidate)   # validate
                return candidate
            except json.JSONDecodeError:
                continue
    return cleaned   # return as-is; caller will raise


# ── client ─────────────────────────────────────────────────────────────────

class GeminiClient:
    def __init__(self, api_key: Optional[str] = None):
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError(
                "Gemini API key required. Set GEMINI_API_KEY env var or pass --key YOUR_KEY"
            )
        self._client = genai.Client(api_key=key)

    # ── throttle ──────────────────────────────────────────────────────────

    def _throttle(self):
        global _last_call_time
        elapsed = time.time() - _last_call_time
        if elapsed < MIN_INTERVAL:
            wait = MIN_INTERVAL - elapsed
            console.print(f"[dim]  ⏱  rate-limit pause {wait:.1f}s[/dim]")
            time.sleep(wait)
        _last_call_time = time.time()

    # ── raw API call with retry ────────────────────────────────────────────

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2, min=6, max=90),
        reraise=True,
    )
    def _call_api(self, prompt: str, system: str) -> str:
        self._throttle()

        config = types.GenerateContentConfig(
            max_output_tokens=MAX_TOKENS,
            temperature=0.2,
        )
        if system:
            config.system_instruction = system

        response = self._client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=config,
        )

        # Defensive: handle blocked / empty responses
        if not response.candidates:
            raise ValueError("API returned no candidates — prompt may have been blocked")

        text = response.text
        if not text or not text.strip():
            raise ValueError("API returned empty text")

        return text

    # ── public interface ───────────────────────────────────────────────────

    def complete(
        self,
        prompt: str,
        system: str = "",
        use_cache: bool = True,
        label: str = "",
    ) -> str:
        tag = f"[{label}] " if label else ""
        key = _cache_key(prompt, system)

        if use_cache:
            cached = _load_cache(key)
            if cached:
                console.print(f"[dim]  💾 {tag}cache hit[/dim]")
                return cached

        console.print(f"[cyan]  🤖 {tag}calling Gemini ({MODEL_NAME})…[/cyan]")
        text = self._call_api(prompt, system)

        if use_cache:
            _save_cache(key, text)

        return text

    def complete_json(
        self,
        prompt: str,
        system: str = "",
        use_cache: bool = True,
        label: str = "",
    ) -> dict | list:
        """
        Call model and return parsed JSON.
        Adds a JSON-strict instruction to the prompt, strips fences,
        and retries once with a repair prompt if parsing fails.
        """
        json_system = (system + "\n\n" if system else "") + \
            "IMPORTANT: Respond with ONLY valid JSON. No markdown, no explanation, no fences."

        raw = self.complete(prompt, json_system, use_cache, label)

        try:
            return json.loads(_extract_json(raw))
        except json.JSONDecodeError:
            console.print(f"[yellow]  ⚠  JSON parse failed, attempting repair…[/yellow]")
            console.print(f"[dim]{raw[:300]}[/dim]")

        # Repair attempt — ask model to fix its own output
        repair_prompt = (
            f"The following text is supposed to be valid JSON but has errors.\n"
            f"Return ONLY the corrected valid JSON, nothing else:\n\n{raw[:2000]}"
        )
        repair_system = "You are a JSON repair tool. Output only valid JSON."
        repaired = self.complete(repair_prompt, repair_system, use_cache=False, label=f"{label}-repair")

        try:
            return json.loads(_extract_json(repaired))
        except json.JSONDecodeError as e:
            console.print(f"[red]  ✗ JSON repair failed: {e}[/red]")
            console.print(f"[dim]{repaired[:500]}[/dim]")
            raise
