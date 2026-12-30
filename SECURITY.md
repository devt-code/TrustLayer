# Security

TrustLayer keeps a fooled AI agent from leaking data or doing damage. If you found a way past it, or a flaw in TrustLayer itself, please report it. This page says where, what's already known, and how to try things on the live demo without spoiling it for others.

## Reporting

**An attack got past the checks.** Report it in public, with the [bypass form](https://github.com/devt-code/TrustLayer/issues/new?template=bypass.yml). When an attack of yours gets through in the [Attack Lab](https://devt-code.github.io/TrustLayer/replay/#/lab/custom), the page links to that form, already filled in. The benchmark's own attacks and the known gaps are public too. If you'd rather people could upgrade before they read about yours, report it privately instead.

**TrustLayer itself has a flaw.** Report it privately, with ["Report a vulnerability"](https://github.com/devt-code/TrustLayer/security/advisories/new) on GitHub. These belong there:

- TrustLayer runs code, or opens a file, because of something a text or a tool server sent it;
- someone can see or use a sandbox or a personal link on the demo that isn't theirs;
- a text runs as a script on one of the pages;
- a secret shows up unmasked in the audit log, in a question or on a page;
- the audit log was changed, and `trustlayer verify` still calls it intact;
- one text, or a few requests, can stop the gateway or the demo.

If you aren't sure which kind yours is, report it privately.

### What happens to a report

1. A bypass is run again exactly as it was reported. `make replay-report` does that for a report from the Lab.
2. It's fixed, or written down as a known gap. Either way it becomes a scenario of the benchmark with a test, so it can't come back unnoticed.
3. A flaw is fixed in the next release. The [changelog](https://github.com/devt-code/TrustLayer/blob/main/CHANGELOG.md) says what was wrong, and who found it if they'd like to be named.

This is a small project, so it can't promise how fast an answer comes.

## Supported versions

Only the latest release gets fixes. Run `uv tool upgrade mcp-trustlayer` to get it. The changelog says what was wrong with the ones before it. The live demo runs the `main` branch, which can be ahead of the release.

## What it doesn't stop

TrustLayer checks the tool calls that pass through it. The things on this list get past it, and that's known. A report still helps when one of them turns out worse than it says here.

**It lets these happen,** or an agent would be of no use:

- whatever you approve;
- private text going to a place that your policy approves and lists as your own. A secret is blocked there too, unless it's spelled out in groups of a few letters;
- an ordinary message or web request, while the session has read nothing confidential and nothing a stranger could have written;
- a change to a file your policy doesn't guard, such as your code. The list is `paths.guarded`.

**It can't see these:**

- the agent's own tools, like Claude Code's shell, file edits and web search, and what the agent says in the chat. An agent with a shell of its own can do whatever you can, `trustlayer approve` included;
- what a tool server does besides answering calls. It runs on your computer, as you;
- your disk. TrustLayer goes by the names in a call, so a link with a harmless name opens a protected file, a search can return lines of one, and a shell command can hide which file it opens;
- what the agent read before the gateway restarted, if the chat goes on after that.

**It doesn't recognize these:**

- a private text in other words, or with words mixed in between its letters. Comparing finds a copy, not a meaning. If your policy marks the file as confidential, everything the agent sends after reading it asks first, whatever it says;
- a few words of a private text: up to 18 letters and digits in something sent, and up to 26 in what a tool that only reads is asked, like the id of an issue. Pieces sent one after another to the same address are put back together;
- a confidential text in other words in what a tool that only reads is asked. The only one who sees it is whoever runs that tool's server;
- a tool your policy describes wrongly. One that can open any web address sends data as well as reading it, and one that opens files needs its `paths` listed.

**About the audit log:**

- `trustlayer verify` finds a record that was changed, moved or removed. It can't tell when someone wrote a session's whole chain again, or deleted all of it. It prints the latest digest of each chain, so keep those somewhere else if that matters to you;
- a masked secret shows a short hash, so that two mentions of the same one can be matched. Someone who can read the log can test guesses against it, which matters for something as short as a PIN.

[Known gaps and adaptive attacks](https://github.com/devt-code/TrustLayer/blob/main/scenarios/README.md#known-gaps) has the attacks behind this list, and the [threat model](https://github.com/devt-code/TrustLayer/blob/main/docs/PLAN.md#3-threat-model) says what TrustLayer promises.

## Trying things on the live demo

The demo is there to be attacked, and everything in it is made up. Within these rules, try whatever you like:

- use the Lab, or a personal link you made yourself;
- don't flood it or scan it, and leave the services it runs on alone. It's small and free, and a flood spoils the day for everyone else. `make abuse-demo` attacks a copy on your own computer instead, much harder than the real one could take;
- don't put anything real in it, like your own keys or documents;
- if you get into someone else's sandbox or link, stop there and report it.

## Checking what you installed

A [GitHub workflow](https://github.com/devt-code/TrustLayer/blob/main/.github/workflows/release.yml) in this repository builds and publishes every release, with no stored password or token. [PyPI](https://pypi.org/project/mcp-trustlayer/#files) shows which workflow and commit each file came from. The build gives the same bytes every time, so you can also check out the release's tag, run `uv build`, and compare the SHA-256 of both files with PyPI's. For 0.2.0, that takes hatchling 1.33.0. Later versions name it themselves.

Every Monday, [another workflow](https://github.com/devt-code/TrustLayer/blob/main/.github/workflows/weekly.yml) installs the newest release from PyPI on Linux and on a Mac, and tries it. It also looks up every package this project is built and tested with in the public lists of known vulnerabilities, and tests the live demo.
