# Spikes

Throwaway experiments live here while they're useful, and go once they've answered their question.

The first one was a pass-through between Claude Desktop and a fake MCP server that logged every message. It answered stage 0's questions about the protocol (see `devlog/2026-11-25-foundations-and-baseline.md`). The gateway in `src/trustlayer/gateway/` replaced it, so it was removed for the 0.1.0 release. It's still in the git history, up to commit 1e821e6.
