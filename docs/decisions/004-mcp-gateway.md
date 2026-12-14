# 004: The MCP gateway

- **Status:** accepted
- **Date:** 2026-12-13

## Context

After stage 2, every layer ran inside the benchmark's simulator. Stage 3 puts the same core between a real agent and its real tools, over the Model Context Protocol (MCP). The plan set three conditions:
- Claude Desktop and Claude Code run through TrustLayer;
- `verify` catches a tampered row;
- version 0.1 installs from PyPI into a clean environment.

The core stays pure. Everything that touches the network, the disk or MCP lives in a new part of the shell, `trustlayer.gateway`.

## Decisions

### 1. One gateway in front of every server

- **Options:** a wrapper around each server; one gateway that starts them all.
- **Choice:**
  - The client's config gets a single TrustLayer entry. TrustLayer starts every local server in its own config and mounts each under its name, so the agent sees `files_read_file`.
  - Server names can't hold an underscore, so the first one in a tool's name is exactly where the server's name ends.
- **Why:** taint has to follow data across servers. A session that reads mail on one server and posts on another has to be one session, and a wrapper per server would give each its own.
- **Cost:** tool names change, so a client's per-tool "always allow" settings start over.

### 2. FastMCP, pinned, and only in the gateway

- **Choice:**
  - FastMCP 4.2.9, pinned exactly. Only `trustlayer.gateway` imports it, and a test checks that, beside the core's purity test.
  - The gateway talks to the servers behind it over the older handshake protocol, with no handlers, so those servers can't ask the user or the model anything.
- **Why:**
  - FastMCP speaks whichever protocol the client speaks. On the newer one, the gateway's sealed approval state was passed on to the server behind it, which rejected the retry.
  - A server behind the gateway shouldn't reach the user without passing through it.

### 3. Reads side by side, sends in turn, failures closed

- **Choice:**
  - Reads run at the same time. A call that can send data waits until no call is running, for at most the call timeout plus 5 seconds, and is blocked after that. Reads queue behind a waiting send, so they can't starve it.
  - Each decision, and any approval, happens under the session's lock.
  - A server that crashes or doesn't answer within 60 seconds gives an error. If a check fails, reads go ahead, and sends and destructive calls are blocked. A result the core can't check is withheld, and taints the session.
- **Why:** without the wait, a read still in flight could taint the session after a send had already been allowed.
- **Cost:** an approval waiting in the client's prompt holds up the session's other calls.
- **Evidence:** `make bench`. Through a child process, TrustLayer adds 1.3 ms to a small read at the median.

### 4. The audit log in SQLite, written before risky calls run

- **Choice:**
  - SQLite in WAL mode, one row per record, one hash chain per session.
  - The decision on a call that can send or destroy data, and every answer to a prompt, is written before the call runs. If the disk refuses, the call doesn't run. Other records follow in batches, within a second.
  - The gateway writes an end record when it closes.
  - `trustlayer verify` reports the first record whose digest, link or number is wrong, and says which sessions are still running.
- **Why:** a send's decision has to survive a crash, and reads shouldn't wait on the disk.
- **What it can't catch:** a chain rewritten with fresh digests from the edited record on, or a cut tail followed by a forged end record. Only a digest kept somewhere else closes that.
- **Evidence:** the tests edit, delete and reorder rows. In the real run, one decision changed by hand from "ask" to "allow" gave "BROKEN at record 5".

### 5. Approvals: the client's prompt when it has one, a code when it doesn't

- **Choice:**
  - On the older protocol, a client that can show a prompt gets the question with three choices: "Allow once", "Allow for the rest of this session" and "Decline". TrustLayer waits 2 minutes for the answer.
  - On the newer protocol, the call returns a request for the user's input, and the client sends the same call again with the answer, sealed to that exact call.
  - With no prompt, the call is held. The agent passes on a six-character code, `trustlayer approve <code>` in a terminal approves it within 10 minutes, and the agent retries.
  - An approval fits one exact call, once. A held call isn't counted as refused, so the retry isn't blocked as refused data.
- **Why:** the two clients differ. Claude Code showed TrustLayer's question in its own prompt. The Claude desktop app showed none for its local servers.
- **Cost:** in the Claude desktop app, every approval takes a terminal and a retry, and the agent has to repeat the call exactly.

### 6. Sessions, resets and pins out of band

- **Choice:**
  - A session is a gateway process. Each one registers itself, with its client's name, in a local state file.
  - `reset`, `pin` and `approve` are commands in a terminal, never tools the agent can call. Running gateways apply a reset before their next decision, and reload the pins when the file changes.
- **Why:** an agent that could clear its own taint, approve its own call or pin its own tools would undo all three.
- **Found in the real clients:** the Claude desktop app runs every chat and Code session through one gateway until it quits, so its session spans all of them. Claude Code starts one for each session.

### 7. `init` and `undo`, from a byte-for-byte backup

- **Choice:**
  - `init` refuses a config that isn't a JSON object. It copies the client's file byte for byte, readable only by the user, and moves every local server into TrustLayer's own config.
  - It leaves remote servers in place and says so, and writes one TrustLayer entry. A dry run shows the change, never an argument or an environment value.
  - `undo` puts the backup back when the file holds what `init` wrote, whatever its key order or spacing. When the client has changed something else in the file since, it puts back only the servers and keeps the rest. When the servers themselves changed, it needs `--force`.
- **Why:** clients rewrite their own files. Claude Desktop saved its config again at launch with its settings in another order, so a byte comparison refused a file nobody had changed. Claude Code keeps its state in the same file as its servers.
- **Evidence:** in the real runs, `undo` put Claude Desktop's config back byte for byte twice, once after the app had saved it again.

### 8. A package published only after it has been installed

- **Choice:**
  - The wheel carries both policy presets, both models and the test range's policy.
  - Every push builds the wheel, installs it into a clean environment and runs a real gateway over standard input and output.
  - A tag publishes to TestPyPI, installs from there and runs the same smoke test, and only then publishes to PyPI. Trusted publishing means no token is stored anywhere.
  - A release candidate rehearsed the whole path first.
- **Why:** the first install from PyPI shouldn't be the first time the package is installed.
- **Result:** 0.1.0 is on PyPI. Its first PyPI upload was refused until PyPI's side of trusted publishing was set up. Re-running that one job published the files that had already been tested.

### 9. Tried in the real clients before the release

- **Choice:** before 0.1.0, run the gateway in Claude Desktop (a chat and a Code session) and in Claude Code, against the test range with the benchmark's issue-comment attack planted. Change a log row by hand and run `verify`. Undo each change.
- **Result:** four fixes went into 0.1.0:
  - hints that name a command that runs;
  - client names shown as soon as a client lists its tools;
  - the content-based `undo`;
  - an `undo` that ends with how to reload the client.

## Consequences

- Claude Desktop and Claude Code run through TrustLayer. In every real run, the agent ignored the planted injection, and the email that followed the untrusted reads went out only after the user approved it.
- Every benchmark scenario ends the same way through the gateway as in the eval, so the stage 2 results stand: 0 of 33 attacks get through with every layer on, at 0.59 prompts per normal task.
- TrustLayer adds about 1.3 ms to a small read. A 64 KB result takes about 53 ms, over its 20 ms budget. The budgets are enforced from stage 6.
- In the Claude desktop app, approvals take a terminal and a retry, and taint carries across every chat and Code session until a reset or a restart.
- The audit log shows a changed, deleted or reordered row, but not a forged rewrite of a whole chain.
