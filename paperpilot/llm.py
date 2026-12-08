"""Groq adapter; retrieved passages are sent to the configured cloud provider."""
import os
import httpx
from functools import lru_cache
from .config import settings
from .prompts import SYSTEM, COMPARE_SYSTEM

@lru_cache(maxsize=1)
def client():
    return httpx.Client(timeout=httpx.Timeout(45.0, connect=10.0))

def complete(system, user, max_tokens=1400):
    key = os.getenv('GROQ_API_KEY','').strip()
    if not key:
        raise RuntimeError('Set GROQ_API_KEY in Streamlit Secrets or your local .env.')
    try:
        r = client().post('https://api.groq.com/openai/v1/chat/completions', headers={'Authorization':f'Bearer {key}'}, json={
            'model':settings.model,'messages':[{'role':'system','content':system},{'role':'user','content':user}],
            'max_completion_tokens':max_tokens,'temperature':0.2,
            **({'response_format':{'type':'json_object'}} if system in (SYSTEM, COMPARE_SYSTEM) else {}),
            **({'reasoning_effort':'low'} if settings.model.startswith('openai/gpt-oss-') else {})})
        r.raise_for_status()
        text = r.json()['choices'][0]['message']['content']
        if not text or not text.strip():
            raise RuntimeError('Model returned an empty answer. Retry or change LLM_MODEL.')
        return text.strip()
    except httpx.HTTPStatusError as e:
        code=e.response.status_code
        if code==413:
            raise RuntimeError('Groq request too large (413). Select fewer papers or comparison aspects.') from None
        if code==429:
            raise RuntimeError('Groq rate limit reached (429). Try again after the provider limit resets; no automatic retries.') from None
        if code in (401,403):
            raise RuntimeError('Groq authentication or model access failed. Check the key and model in Secrets.') from None
        raise RuntimeError(f'LLM provider error ({code}). Check model availability or provider status.') from None
    except httpx.RequestError:
        raise RuntimeError('Could not reach the LLM provider. Check your connection or try again.') from None
