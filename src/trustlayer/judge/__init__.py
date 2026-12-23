"""The Gemma judge: a language model asked, in the background, about unclear cases.

The judge can only make a decision stricter, and on its own it can raise a call to "ask",
never to "block" (`trustlayer.core.merge`). This package is the part that talks to the
model: Gemma through Google's Gemini API, or a local model through Ollama (`client`); the
two questions it asks (`prompts`); reading and keeping its answers (`verdicts`); and, for
the gateway, asking in the background within the project's rate limits (`scheduler`,
`service`), and going off for the day when the quota is used up; and how it's switched
off and where its key comes from (`settings`). `fake` stands in for the model in tests and
`make bench`. The core never imports it, since the core stays pure, and nothing outside
this package imports httpx2.
"""
