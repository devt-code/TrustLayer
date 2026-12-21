"""The Gemma judge: a language model asked, in the background, about unclear cases.

The judge can only make a decision stricter, and on its own it can raise a call to "ask",
never to "block" (`trustlayer.core.merge`). This package is the part that talks to the
model: Gemma through Google's Gemini API, or a local model through Ollama. The core never
imports it, since the core stays pure, and nothing outside this package imports httpx2.
"""
