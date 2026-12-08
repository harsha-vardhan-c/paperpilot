"""Groq adapter; retrieved passages are sent to the configured cloud provider."""
import os
import httpx
from functools import lru_cache
from .config import settings

@lru_cache(maxsize=1)
def client():
    return httpx.Client(timeout=httpx.Timeout(45.0, connect=10.0))

def complete(system, user, max_tokens=1400):
    key = os.getenv('GROQ_API_KEY','').strip()
    if not key:
        raise RuntimeError('Add GROQ_API_KEY to .env and restart PaperPilot.')
    try:
        r = client().post('https://api.groq.com/openai/v1/chat/completions', headers={'Authorization':f'Bearer {key}'}, json={
            'model':settings.model,'messages':[{'role':'system','content':system},{'role':'user','content':user}],
            'max_completion_tokens':max_tokens,'temperature':0.2,
            **({'reasoning_effort':'low'} if settings.model.startswith('openai/gpt-oss-') else {})})
        r.raise_for_status()
        text = r.json()['choices'][0]['message']['content']
        if not text or not text.strip():
            raise RuntimeError('Model returned an empty answer. Retry or change LLM_MODEL.')
        return text.strip()
    except httpx.HTTPStatusError as e:
        raise RuntimeError(f'LLM provider error ({e.response.status_code}). Check API key, model access or quota.') from None
    except httpx.RequestError:
        raise RuntimeError('Could not reach the LLM provider. Check your connection or try again.') from None
