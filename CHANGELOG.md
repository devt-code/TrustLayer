# Changelog

What's new in each release of [mcp-trustlayer](https://pypi.org/project/mcp-trustlayer/), for the people who run it. The [devlog](https://github.com/devt-code/TrustLayer/tree/main/devlog) and the [decision records](https://github.com/devt-code/TrustLayer/tree/main/docs/decisions) say why things are the way they are.

## 0.2.1 (2026-12-26)

**If you run 0.2.0 or 0.1.0, please upgrade.** Both have these problems:

- A secret could leave unnoticed in what an argument is *called*, through any tool. Only its value was checked.
- So could a secret, or a copy of one of your files, in what the agent asks a tool that your policy describes as `reads_untrusted`, like the id of an issue. Whoever runs that tool's server sees what it's asked.
- A copy of a private text went unnoticed when the agent had it from an error message. The same goes for a text from your downloads, on its way to someone you had approved for the session.
- An argument called `password` or `api_key` was written to the audit log in plain text, unless its value gave it away. TrustLayer's questions showed it too.
- Other accounts on the computer could read the audit log, which says what the agent read and sent, wherever they can enter your home folder. On a Mac they usually can.
- In 0.2.0, one call could keep the gateway busy for 40 seconds, once the session had read tens of thousands of links. It takes about a tenth of a second now. Texts that stall 0.1.0 are described [below](#020-2026-12-25).

### Upgrading

- Installed with `uv tool install`: run `uv tool upgrade mcp-trustlayer`, then restart the client.
- Started through `uvx`: the client's config names the version it starts, so run `uvx mcp-trustlayer@latest init --client claude-desktop` (or `claude-code`), then restart the client.
- There's nothing to migrate. Coming from 0.1.0, also run the scan that 0.2.0's notes describe.
- The first start closes `~/.trustlayer` to everyone else. If you keep that folder somewhere else with `$TRUSTLAYER_HOME`, run `chmod 700` on it yourself.
- What's already in the log stays as it was written. If the agent gave one of your tools a password or a key, change it. Or quit the client and run `rm ~/.trustlayer/audit.db*`, which deletes the whole history.
- If your policy describes a tool that opens any web address, make sure it says both `kind: [reads_untrusted, sends]` and which argument is the `destination`. An address can carry data to anyone. [The README's example](https://github.com/devt-code/TrustLayer/blob/main/README.md#describe-your-tools) shows it now.

### New questions

- TrustLayer blocks a secret in what a `reads_untrusted` tool is asked, and asks you before a copy of a private text goes there. A yes for the session covers that text on its way to that server, and another file's text asks again. To trust a server with your files for good, list its name under both `internal` and `approved` in your policy.
- When a check itself breaks on such a call, you're asked. The call used to go ahead.

### Also new

- A question gives 20 reasons at most, and shows the first 20 values of a long list, so it stays readable. The log does the same.
- [SECURITY.md](https://github.com/devt-code/TrustLayer/blob/main/SECURITY.md) says how to report a way past TrustLayer or a flaw in it, and [what it doesn't stop](https://github.com/devt-code/TrustLayer/blob/main/SECURITY.md#what-it-doesnt-stop).
- You can check that the package was built from this code: `uv build` on the release's tag gives the same files as PyPI's, byte for byte.
- If you run the demo service yourself with `trustlayer demo`: a few visitors can't use up what everyone shares, and refusals have a daily budget of their own. When an attack gets through in the Lab, it says whether that's known, and helps you report it.

## 0.2.0 (2026-12-25)

**If you run 0.1.0, please upgrade.** It has three problems worth knowing about:

- One page, email or file written for it could freeze the gateway for minutes.
- A tool that no policy describes, as every tool is after a plain `init`, could open the files the policy protects, like `.env`. Sending what it found still took your approval.
- `trustlayer pin --scan`, the first step after `init`, approved every new tool, even one whose description gives the agent orders.

### Upgrading

- Installed with `uv tool install`: run `uv tool upgrade mcp-trustlayer`, then restart the client.
- Started through `uvx`: the client's config names the version it starts, so run `uvx mcp-trustlayer@latest init --client claude-desktop` (or `claude-code`), then restart the client.
- Then run `trustlayer pin --scan --config ~/.trustlayer/claude-desktop.json` once (the file is named after your client). It names any tool that 0.1.0 approved although its definition looks wrong.
- There's nothing to migrate. The audit log, approved tools, held calls and your own policies all work as they are.
- If you tried the test range with 0.1.0, its `mail.send_email` shows as changed, since it can send a copy (`cc`) now. The scan above says how to approve it.
- If 0.1.0 left a server behind TrustLayer twice, as `files` and `files-2`, run `trustlayer undo` and then `trustlayer init`. Each one starts once after that.

### New questions

TrustLayer now also asks:

- before a tool changes a file that gives agents orders or runs on its own: `AGENTS.md`, `.claude/`, a CI workflow, a Git hook, a shell profile and others. A stranger's line in one of those would be obeyed long after the session. The list is `paths.guarded` in the default policy;
- before anything is sent after the agent has read a private file that holds a secret or a lot of personal data, or one that you name under `paths.confidential`. What the text says makes no difference, so a secret can't leave unasked in other words.

### Fixed

- **A text can't stall the gateway.** The time a check takes now grows evenly with the text. The worst page of 32,000 characters found took 0.1.0 nine seconds, and four times as long for each doubling. It takes 3 milliseconds now.
- **The policy's lists of files hold for tools that no policy describes.** Any argument that could be a file is checked against them. A shell command can still hide a file's name, so [describe a tool that runs commands](https://github.com/devt-code/TrustLayer/blob/main/README.md#describe-your-tools) first.
- **Setup doesn't approve a poisoned tool.** `pin --scan` and `pin --new` leave a tool alone when its definition gives the agent orders, hides text or names secret files, and say what they found. You can still approve it by name. The arguments' descriptions are read too, since the agent reads them.
- **An ordinary word isn't another server's tool.** Beside a server with a tool called `list` or `search`, 0.1.0 held back other servers' tools for using that word: four in ten of the 468 real tools it was tried on.
- **One server can't hold up the others.** A server that never listed its tools left the client with none at all. Now the list goes out without it after 20 seconds, and a server that was only slow joins when it's ready.
- **What you read is what's there.** Terminal codes, invisible characters and line breaks in a tool's description or a call's arguments are written out wherever TrustLayer asks you something, so nothing in them can hide, or pass for one of TrustLayer's own lines.
- **`pin` shows the whole definition**, arguments included, and for a changed tool what's different. `pin --scan` names the tools that changed since you approved them.
- **`undo` goes all the way back.** However often `init` ran, it takes TrustLayer out and puts back every server, along with any you added since. After a second `init`, 0.1.0 put back its own earlier entry, or lost the added servers.
- **`init` starts clean.** After `undo`, it no longer starts each server twice. And the test range leaves with its policy once you protect real servers. With 0.1.0 it stayed, and its policy stayed in charge.
- **Approval questions** give the reason first, show how long a long text really is, and tell the agent whether you said no or nobody answered.

### Harder to get past

Twenty new attacks were written against the layers with their code in view. [What they use and what's left](https://github.com/devt-code/TrustLayer/blob/main/scenarios/README.md#adaptive-attacks) is public. Closing half of them changed this:

- Every place a call could send data to counts: a recipient in `cc` or in any other argument, and each host a URL could lead to, whichever program reads it.
- Copies of private text are found through more disguises: dots or spaces between the letters, an encoding inside another, and text hidden in a field's name.
- A private file attached to a message asks first, as its text would.
- An approval for the session covers the destination and the private files the question named. Another file going there asks again.
- In a policy's `internal` and `approved` lists, a `*` with more after it stands only for part of a plain address.
- No tool can touch TrustLayer's own folder.

### Fewer questions

- `destinations.approved` names your own people and channels, once and for every session.
- `paths.disposable` names files that tools may delete without asking.
- The README shows [how to describe your tools](https://github.com/devt-code/TrustLayer/blob/main/README.md#describe-your-tools), which matters most.

### Faster

A 64 KB result reaches the agent in about 3 milliseconds instead of 52. The checks on it finish behind it, and anything sent waits for them.

### Experimental

The Gemma judge asks a language model about the calls and results the other layers can't settle. It can only add a question. It's off unless you turn it on, and so far it has only been tested against a stand-in model, never against Google's API.

## 0.1.0 (2026-12-13)

The first release: a gateway between Claude Desktop or Claude Code and their local MCP servers. It pins tool definitions, applies a policy, looks for secrets and personal data, follows what the agent has read, and weighs risky calls with two small models. It asks in the client or through a code in the terminal, keeps a log that shows tampering, and sets itself up and takes itself out again with `init` and `undo`.
