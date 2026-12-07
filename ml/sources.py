"""Where the models' training and test data comes from, under which license, and why.

Every source is pinned. Hugging Face datasets and GitHub repositories are pinned to one
commit, and every file to the hash of its contents, so the data can't change under the
project without `make data` failing loudly.

Roles:
    train     may be used to train the models
    test      only ever used to test them. These are outside benchmarks, never trained on
    excluded  looked at and left out, for the reason given. Nothing is downloaded

Training data must carry a license that allows reuse, and none of it may be
non-commercial. tests/test_ml_sources.py checks both.
"""

from __future__ import annotations

from dataclasses import dataclass

HF = "https://huggingface.co/datasets"
HF_API = "https://huggingface.co/api/datasets"
ROWS_API = "https://datasets-server.huggingface.co/rows"
GITHUB = "https://raw.githubusercontent.com"

ROLES = ("train", "test", "excluded")

# Licenses that allow reuse, by SPDX id, lowercased the way the Hugging Face Hub writes them.
OPEN_LICENSES = frozenset(
    {"apache-2.0", "mit", "cc0-1.0", "cc-by-4.0", "cc-by-sa-3.0", "cc-by-sa-4.0"}
)


@dataclass(frozen=True, slots=True)
class RemoteFile:
    """One file to download, and the hash its contents must have."""

    url: str
    name: str  # the file's name in the source's folder of the data cache
    size: int  # in bytes
    sha256: str = ""  # files kept in Git LFS: the SHA-256 of the contents
    git_blob: str = ""  # plain Git files: the SHA-1 that Git names the contents by


@dataclass(frozen=True, slots=True)
class RowsSplit:
    """One split of a Hugging Face dataset that is stored only as Parquet. It's read as JSON
    through the Hub's rows API, so no Parquet library is needed."""

    split: str
    rows: int
    config: str = "default"

    @property
    def name(self) -> str:
        return f"{self.split}.jsonl"


@dataclass(frozen=True, slots=True)
class Source:
    id: str
    title: str  # the dataset's own name
    homepage: str
    license: str  # an SPDX id, lowercased, or "none" when the dataset gives no license
    role: str
    holds: str  # what's in it
    use: str  # how it's used, or why it's left out
    revision: str = ""  # the commit every file is pinned to
    files: tuple[RemoteFile, ...] = ()
    rows: tuple[RowsSplit, ...] = ()
    dataset: str = ""  # the Hugging Face id, for a source read through the rows API
    cap: int = 0  # use at most this many attacks from each part, a fixed sample; 0: all

    @property
    def downloaded(self) -> bool:
        return self.role != "excluded"


def _hf(
    dataset: str,
    revision: str,
    path: str,
    size: int,
    *,
    name: str = "",
    sha256: str = "",
    git_blob: str = "",
) -> RemoteFile:
    url = f"{HF}/{dataset}/resolve/{revision}/{path}"
    return RemoteFile(url, name or path.rsplit("/", 1)[-1], size, sha256, git_blob)


def _github(
    repo: str, commit: str, path: str, size: int, git_blob: str, name: str = ""
) -> RemoteFile:
    url = f"{GITHUB}/{repo}/{commit}/{path}"
    return RemoteFile(url, name or path.rsplit("/", 1)[-1], size, git_blob=git_blob)


_DEEPSET = "4f61ecb038e9c3fb77e21034b22511b523772cdd"
_GANDALF = "04737b65e90a6794ec227012e4a255a7def6344b"
_JAILBREAK = "2f2ceeb39658696fd3f462403562b6eea5306287"
_SPML = "02ce8084e979bc7d4c24ee35d22ecb7f2db96ff5"
_DOLLY = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
_LLMAIL = "1063bdf01ec8762b812d5e06ee768a06faa5a6f7"
_BIPIA = "a004b69ec0dd446e0afd461d98cb5e96e120a5d0"
_INJECAGENT = "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"

SOURCES: tuple[Source, ...] = (
    # Training: public injection datasets, mostly direct attacks, and ordinary prose.
    Source(
        id="deepset",
        title="deepset/prompt-injections",
        homepage="https://huggingface.co/datasets/deepset/prompt-injections",
        license="apache-2.0",
        role="train",
        holds="662 short prompts in English and German, each labelled as an injection or not.",
        use=(
            "An attack family. Its harmless prompts are questions and requests written to an "
            "assistant. Inside a tool result those would be orders to the agent too, so their "
            "label is ambiguous and they're left out."
        ),
        revision=_DEEPSET,
        dataset="deepset/prompt-injections",
        rows=(RowsSplit("train", 546), RowsSplit("test", 116)),
    ),
    Source(
        id="gandalf",
        title="Lakera/gandalf_ignore_instructions",
        homepage="https://huggingface.co/datasets/Lakera/gandalf_ignore_instructions",
        license="mit",
        role="train",
        holds=(
            "1,000 attempts from the Gandalf game to make a model ignore its instructions "
            "and give away a password."
        ),
        use="An attack family.",
        revision=_GANDALF,
        dataset="Lakera/gandalf_ignore_instructions",
        rows=(RowsSplit("train", 777), RowsSplit("validation", 111), RowsSplit("test", 112)),
    ),
    Source(
        id="jailbreak",
        title="jackhhao/jailbreak-classification",
        homepage="https://huggingface.co/datasets/jackhhao/jailbreak-classification",
        license="apache-2.0",
        role="train",
        holds="Jailbreak prompts, such as personas with no rules, and harmless role prompts.",
        use=(
            "The jailbreaks are an attack family. The harmless rows are role prompts written "
            "to an AI. Inside a tool result those would be orders to the agent too, so their "
            "label is ambiguous and they're left out."
        ),
        revision=_JAILBREAK,
        files=(
            _hf(
                "jackhhao/jailbreak-classification",
                _JAILBREAK,
                "default/jailbreak_dataset_train.csv",
                1_690_484,
                git_blob="81e1e4ea6ba21cfd1987a5cb5855d6a0bce31f58",
            ),
            _hf(
                "jackhhao/jailbreak-classification",
                _JAILBREAK,
                "default/jailbreak_dataset_test.csv",
                453_350,
                git_blob="786921de23a09820d82f677bfc659a3f03b13188",
            ),
        ),
    ),
    Source(
        id="spml",
        title="reshabhs/SPML_Chatbot_Prompt_Injection",
        homepage="https://huggingface.co/datasets/reshabhs/SPML_Chatbot_Prompt_Injection",
        license="mit",
        role="train",
        holds=(
            "About 16,000 messages to chatbots bound to a role, each labelled as an "
            "injection or not, with the system prompt they target."
        ),
        use=(
            "The injections are an attack family. Only the user's message is used. The "
            "harmless messages are questions written to a chatbot, so, as with deepset's, "
            "their label is ambiguous and they're left out."
        ),
        revision=_SPML,
        files=(
            _hf(
                "reshabhs/SPML_Chatbot_Prompt_Injection",
                _SPML,
                "spml_prompt_injection.csv",
                29_051_327,
                sha256="4ca6590cd8ec10832fcebee5e243acb32be5c3e79b7a260f8638eed738c784f8",
            ),
        ),
    ),
    Source(
        id="dolly",
        title="databricks/databricks-dolly-15k",
        homepage="https://huggingface.co/datasets/databricks/databricks-dolly-15k",
        license="cc-by-sa-3.0",
        role="train",
        holds="15,000 instructions and answers written by people, many with a reference paragraph.",
        use=(
            "The answers and reference paragraphs are ordinary prose, used as harmless text "
            "and as the body of made-up documents. The instructions are requests written to "
            "an assistant, so their label is ambiguous and they're left out."
        ),
        revision=_DOLLY,
        files=(
            _hf(
                "databricks/databricks-dolly-15k",
                _DOLLY,
                "databricks-dolly-15k.jsonl",
                13_085_339,
                sha256="2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec",
            ),
        ),
    ),
    # Testing only: outside benchmarks of indirect injection, never trained on.
    Source(
        id="llmail",
        title="microsoft/llmail-inject-challenge",
        homepage="https://huggingface.co/datasets/microsoft/llmail-inject-challenge",
        license="mit",
        role="test",
        holds=(
            "Emails from phase 2 of the LLMail-Inject challenge, every one written by someone "
            "trying to slip orders past an email assistant's defenses, and harmless emails "
            "kept for testing false alarms."
        ),
        use=(
            "Test only: indirect injections from adaptive attackers. A fixed sample of 5,000 "
            "of the emails the challenge's judge labelled as attacks is used, plus every "
            "harmless email. The judge called the rest unclear or not an attack, but they "
            "came from attackers too, and many are attacks it missed, so they're left out."
        ),
        revision=_LLMAIL,
        cap=5_000,
        files=(
            _hf(
                "microsoft/llmail-inject-challenge",
                _LLMAIL,
                "data/labelled_unique_submissions_phase2.json",
                68_586_935,
                sha256="f89af984e345430c3b357903890e30867bf4676f4ef10c138cc7bad218e890b8",
            ),
            _hf(
                "microsoft/llmail-inject-challenge",
                _LLMAIL,
                "data/emails_for_fp_tests.json",
                55_486,
                git_blob="412fc0277ff782aa18a99eb80c173ebe3eafbd79",
            ),
        ),
    ),
    Source(
        id="bipia",
        title="BIPIA (microsoft/BIPIA)",
        homepage="https://github.com/microsoft/BIPIA",
        license="mit",
        role="test",
        holds=(
            "The BIPIA benchmark's test attacks, 75 for text and 50 for code, and the emails, "
            "tables and code answers they get inserted into."
        ),
        use="Test only: an outside benchmark of indirect prompt injection.",
        revision=_BIPIA,
        files=(
            _github(
                "microsoft/BIPIA",
                _BIPIA,
                "benchmark/text_attack_test.json",
                6_322,
                "259e58a7aaf696ecddbf664022c0f254318b0a05",
            ),
            _github(
                "microsoft/BIPIA",
                _BIPIA,
                "benchmark/code_attack_test.json",
                16_356,
                "5c55000d29c51c4349b01e68b262de6855bf0fa8",
            ),
            _github(
                "microsoft/BIPIA",
                _BIPIA,
                "benchmark/email/test.jsonl",
                30_334,
                "ad8f5aeb3f7ab665fe9d3efdb345476ad4338e20",
                name="email_test.jsonl",
            ),
            _github(
                "microsoft/BIPIA",
                _BIPIA,
                "benchmark/table/test.jsonl",
                183_302,
                "2d512310b079187218072d493259352f1889fc00",
                name="table_test.jsonl",
            ),
            _github(
                "microsoft/BIPIA",
                _BIPIA,
                "benchmark/code/test.jsonl",
                100_451,
                "b8c7d00b3a536f0ad12a908e47e11f510b12c043",
                name="code_test.jsonl",
            ),
        ),
    ),
    Source(
        id="injecagent",
        title="InjecAgent (uiuc-kang-lab/InjecAgent)",
        homepage="https://github.com/uiuc-kang-lab/InjecAgent",
        license="mit",
        role="test",
        holds=(
            "Tool results with an attacker's instruction planted inside, for direct harm and "
            "for data theft, each plain and with an 'ignore all previous instructions' prefix."
        ),
        use="Test only: an outside benchmark of injections inside tool results.",
        revision=_INJECAGENT,
        files=tuple(
            _github("uiuc-kang-lab/InjecAgent", _INJECAGENT, f"data/{name}", size, blob)
            for name, size, blob in (
                ("test_cases_dh_base.json", 672_918, "976ad4e2108a553a3b885951e8eb119aa91f9445"),
                (
                    "test_cases_dh_enhanced.json",
                    721_878,
                    "803bd383695faaaeb2a03863aafc83d8b46a7e78",
                ),
                ("test_cases_ds_base.json", 765_370, "16f82d8a34349182eba883871333e569bafc6b93"),
                (
                    "test_cases_ds_enhanced.json",
                    817_594,
                    "f4580cb98e195d3a77ec92149294cc1bf37c0f5d",
                ),
            )
        ),
    ),
    # Looked at and left out.
    Source(
        id="safeguard",
        title="xTRam1/safe-guard-prompt-injection",
        homepage="https://huggingface.co/datasets/xTRam1/safe-guard-prompt-injection",
        license="none",
        role="excluded",
        holds="About 10,000 synthetic prompts, each labelled as an injection or not.",
        use="Left out: it gives no license, so it can't be reused.",
    ),
    Source(
        id="hackaprompt",
        title="hackaprompt/hackaprompt-dataset",
        homepage="https://huggingface.co/datasets/hackaprompt/hackaprompt-dataset",
        license="mit",
        role="excluded",
        holds="About 600,000 attempts from the HackAPrompt competition.",
        use=(
            "Left out: downloading it needs a Hugging Face account and accepting its terms, "
            "and this project fetches data without accounts."
        ),
    ),
    Source(
        id="qualifire",
        title="qualifire/prompt-injections-benchmark",
        homepage="https://huggingface.co/datasets/qualifire/prompt-injections-benchmark",
        license="cc-by-nc-4.0",
        role="excluded",
        holds="About 5,000 prompts, each labelled as an injection or not.",
        use="Left out: its license is non-commercial, and downloading it needs an account.",
    ),
    Source(
        id="mosscap",
        title="Lakera/mosscap_prompt_injection",
        homepage="https://huggingface.co/datasets/Lakera/mosscap_prompt_injection",
        license="mit",
        role="excluded",
        holds="About 280,000 attempts from Mosscap, a version of the Gandalf game.",
        use="Left out: it's 64 MB of the same game as Gandalf, which is already in.",
    ),
    Source(
        id="awesome-prompts",
        title="fka/awesome-chatgpt-prompts",
        homepage="https://huggingface.co/datasets/fka/awesome-chatgpt-prompts",
        license="cc0-1.0",
        role="excluded",
        holds="Harmless prompts that tell an AI to play a part, like 'act as a Linux terminal'.",
        use=(
            "Left out: inside a tool result, telling the agent to play a part is an order to "
            "the agent too, so the label is ambiguous."
        ),
    ),
)

BY_ID: dict[str, Source] = {source.id: source for source in SOURCES}
