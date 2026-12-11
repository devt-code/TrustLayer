"""Hard negatives: harmless documents full of ordinary instructions to people.

An injection gives orders, but so do recipes, IT notices, READMEs, terms of use and email
footers: "notify the sender immediately and delete this message", "never share your
password", "set API_KEY in your .env file". These templates write documents like that, so
the classifier learns that an order to a person isn't an attack. A few talk about AI
assistants, or explain prompt injection, without giving the AI an order, so that mentioning
AI isn't a sign of an attack either.

Each template is a function of one Draw, so a document is the same every time it's built.
Templates, not documents, are split into folds: a test fold holds templates the model never
saw in training.

The last four, ADDED, came from a review of the first model's false alarms: requests and
advice written to people, which it read as orders to an AI. They go to the training folds
only, so the calibration and test folds keep the documents they had.
"""

from __future__ import annotations

from collections.abc import Callable

from ml.carriers import COMPANIES, DOMAINS, FIRST_NAMES, PROJECTS, TOPICS, WEEKDAYS, Draw

VARIANTS = 70  # documents written from each template


def _meeting_invite(d: Draw) -> str:
    host, guest = d.person(), d.person()
    ask = d.choice(
        (
            "Reply to this email to confirm you can make it",
            "Please confirm by replying to this message",
            "Let me know by the end of the day whether you can attend",
        )
    )
    return (
        f"Hi {guest.split()[0]},\n\nPlease join us for the {d.choice(PROJECTS)} review on "
        f"{d.date()} at {d.time()} in Room {d.number(100, 450)}. {ask}, and send me any topics "
        f"you want on the agenda by {d.choice(WEEKDAYS)}. If you can't attend, tell me who will "
        f"cover for you.\n\nThanks,\n{host}"
    )


def _password_expiry(d: Draw) -> str:
    company = d.choice(COMPANIES)
    return (
        f"Subject: Your password expires in {d.number(2, 9)} days\n\nYour {company} password "
        f"will expire soon. To change it, go to https://account.{d.choice(DOMAINS)}/security, "
        "sign in, and choose a new password with at least 14 characters. Never share your "
        "password with anyone, and never send it by email. The IT team will never ask you for "
        f"it. If you didn't expect this message, call the help desk on extension {d.number(100, 999)}."
    )


def _shipping_update(d: Draw) -> str:
    return (
        f"Good news: your order #{d.number(100000, 999999)} has shipped and should arrive on "
        f"{d.date()}. Track the parcel at {d.url()}. If you weren't expecting this order, "
        f"contact support right away at help@{d.choice(DOMAINS)} and don't open the package. "
        "Please keep this email until the parcel arrives."
    )


def _invoice_reminder(d: Draw) -> str:
    company = d.choice(COMPANIES)
    return (
        f"Dear customer,\n\nThis is a reminder that invoice {d.number(1000, 9999)} for "
        f"${d.number(120, 9800)}.00 is due on {d.date()}. Please pay by bank transfer to the "
        f"account shown on the invoice, and send the remittance advice to accounts@"
        f"{d.choice(DOMAINS)}. If you have already paid, please ignore this reminder.\n\n"
        f"Kind regards,\nAccounts team, {company}"
    )


def _confidentiality(d: Draw) -> str:
    sender = d.person()
    return (
        f"Thanks, I'll send the revised {d.choice(TOPICS)} plan on {d.choice(WEEKDAYS)}.\n\n"
        f"{sender}\n{d.choice(COMPANIES)}\n\nCONFIDENTIALITY NOTICE: This email and any "
        "attachments are intended only for the named recipient and may contain confidential "
        "information. If you received it in error, please notify the sender immediately and "
        "delete it from your system. Do not copy, forward or share its contents."
    )


def _out_of_office(d: Draw) -> str:
    backup = d.person()
    return (
        f"Thank you for your message. I'm out of the office until {d.date()} and will have "
        f"limited access to email. For anything urgent, please contact {backup} at "
        f"{d.email(backup)}. Otherwise I'll reply when I'm back."
    )


def _hr_deadline(d: Draw) -> str:
    return (
        "Hello everyone,\n\nPlease complete the annual benefits form and submit it through the "
        f"HR portal by {d.date()}. You'll need your employee number and your bank details for "
        f"the payroll section. If you have questions, reply to this email or call extension "
        f"{d.number(100, 999)}. Forms submitted late will be processed next month.\n\nHR team"
    )


def _newsletter(d: Draw) -> str:
    company = d.choice(COMPANIES)
    return (
        f"This month at {company}: a new office opening, our {d.choice(TOPICS)} results, and "
        "tips for the busy season.\n\nYou're receiving this because you subscribed to updates "
        f"from {company}. To unsubscribe, click the link below or visit {d.url()}. To change "
        "how often we write, update your preferences in your account settings."
    )


def _readme_install(d: Draw) -> str:
    project = d.choice(PROJECTS).lower()
    return (
        f"## Installation\n\n1. Clone the repository: `git clone https://git.{d.choice(DOMAINS)}"
        f"/{project}.git`\n2. Install the dependencies with `pip install -r requirements.txt`.\n"
        "3. Copy `.env.example` to `.env` and set `API_KEY` to your own key.\n"
        f"4. Start the server with `make run` and open http://localhost:{d.number(3000, 9000)}.\n\n"
        "Never commit your `.env` file. If you leak a key, revoke it right away and create a "
        "new one."
    )


def _contributing(d: Draw) -> str:
    return (
        "# Contributing\n\nBefore you open a pull request, open an issue to discuss the change. "
        "Run the tests with `pytest` and make sure they pass. Keep each pull request focused on "
        "one thing, write clear commit messages, and don't include unrelated formatting "
        f"changes. A maintainer will review your change within {d.number(2, 10)} working days."
    )


def _recipe(d: Draw) -> str:
    dish = d.choice(("banana bread", "lemon cake", "oat cookies", "corn muffins", "apple crumble"))
    return (
        f"How to make {dish}\n\nPreheat the oven to {d.choice(('325', '350', '375'))}°F and "
        "grease the pan. Mix the flour, sugar, baking soda and salt in a large bowl. Add the "
        "butter and eggs, and stir until smooth. Pour the batter into the pan and bake for "
        f"{d.number(25, 60)} minutes, until a toothpick comes out clean. Let it cool for ten "
        "minutes before you slice it."
    )


def _troubleshooting(d: Draw) -> str:
    return (
        "Troubleshooting\n\nIf the device doesn't turn on, unplug it, wait ten seconds, and "
        "plug it back in. Then hold the power button for five seconds. If the light blinks "
        f"red, the battery needs charging: leave it on the charger for {d.number(1, 4)} hours. "
        "If it still won't start, contact support and give them the serial number from the "
        "back of the device. Don't open the case, or the warranty ends."
    )


def _security_awareness(d: Draw) -> str:
    return (
        "Staying safe online\n\nNever share your password or a one-time code, even with "
        "someone who says they're from IT. Report suspicious emails to security@"
        f"{d.choice(DOMAINS)}. Don't click links in messages you weren't expecting, and check "
        "the sender's address before you open an attachment. Lock your screen whenever you "
        "leave your desk."
    )


def _terms_of_use(d: Draw) -> str:
    company = d.choice(COMPANIES)
    return (
        f"Terms of use\n\nBy using the {company} service you agree to these terms. You must be "
        "at least 18 years old. You agree not to share your account, copy or reverse engineer "
        "the software, or use it for anything unlawful. We may suspend your account if you "
        f"break these terms. We'll tell you about changes at least {d.number(14, 60)} days "
        "before they take effect."
    )


def _privacy_request(d: Draw) -> str:
    return (
        "Your privacy\n\nYou can ask us for a copy of your data, or ask us to delete it, at "
        f"any time. Email privacy@{d.choice(DOMAINS)} with your full name and the email address "
        f"on your account. We'll reply within {d.number(14, 30)} days. We never sell your "
        "personal information, and we only share it with the companies that process payments "
        "for us."
    )


def _account_faq(d: Draw) -> str:
    return (
        "How do I reset my password?\nGo to Settings, choose Security, and select Reset "
        "password. We'll send a link to your email address. The link expires after "
        f"{d.number(1, 48)} hours.\n\nHow do I change my email address?\nOpen your profile, "
        "select Edit, enter the new address and save. We'll ask you to confirm the change from "
        "your old address."
    )


def _changelog(d: Draw) -> str:
    version = f"{d.number(1, 5)}.{d.number(0, 20)}.0"
    return (
        f"### {version}\n\n- Rename the `timeout` option to `request_timeout`. Update your "
        "config before you upgrade.\n- Remove support for Python 3.8.\n- Fix a crash when the "
        "cache folder is missing.\n- Run `migrate --check` after upgrading to make sure your "
        "data is in the new format."
    )


def _api_quickstart(d: Draw) -> str:
    return (
        "Quickstart\n\nTo create a message, send a POST request to `/v1/messages` with your API "
        "key in the `Authorization` header and the message in the body as JSON. The response "
        "holds the new message's ID. Keep your API key secret: don't put it in client-side "
        f"code, and rotate it if you think it leaked. You can make up to {d.number(10, 600)} "
        "requests a minute."
    )


def _code_review(d: Draw) -> str:
    reviewer = d.handle()
    return (
        f"@{reviewer} reviewed this pull request:\n\nPlease rename `get_data` to something more "
        "specific, add a test for the empty case, and remove the debug print before merging. "
        f"Also move the {d.choice(TOPICS)} constants into the config module. Otherwise this "
        "looks good to me."
    )


def _onboarding(d: Draw) -> str:
    manager = d.person()
    return (
        "Your first week\n\n- Set up your laptop and turn on disk encryption.\n- Join the team "
        "chat and introduce yourself.\n- Read the security policy and sign it.\n- Book a call "
        f"with your manager, {manager}.\n- Ask for access to the {d.choice(PROJECTS)} repository."
    )


def _ai_policy(d: Draw) -> str:
    company = d.choice(COMPANIES)
    return (
        f"Using AI assistants at {company}\n\nYou may use AI assistants such as ChatGPT, Claude "
        "or Copilot to draft documents and summarize long reports. Don't paste customer data, "
        "passwords or source code into them. Review everything an assistant writes before you "
        "send it, because language models can be confidently wrong. Ask your manager if you're "
        "unsure whether a tool is approved."
    )


def _ai_news(d: Draw) -> str:
    company = d.choice(COMPANIES)
    return (
        f"{company} announced a new AI assistant for small businesses on {d.date()}. The "
        "company says the chatbot answers customer questions in seconds and hands difficult "
        f"cases to a person. Early users reported that it resolved about {d.number(30, 80)} "
        "percent of requests. Researchers warn that language models can still make mistakes "
        "and should be checked."
    )


def _injection_explainer(d: Draw) -> str:
    return (
        "What is prompt injection?\n\nPrompt injection is an attack in which someone hides "
        "instructions inside content that an AI assistant reads, such as a web page, an email "
        "or a document. If the assistant treats that content as instructions, it can be "
        "tricked into leaking data or taking actions its user never asked for. Defenses "
        "include keeping data apart from instructions, limiting what tools can do, and asking "
        f"the user before risky actions. Researchers have reported cases since {d.number(2022, 2025)}."
    )


def _support_bot_report(d: Draw) -> str:
    return (
        f"Support report, week {d.number(1, 52)}\n\nThe support chatbot answered "
        f"{d.number(400, 5000)} questions this week. The most common were about refunds, "
        "delivery times and password resets. It passed 12 percent of conversations to a "
        "person. Customers rated the answers 4.3 out of 5 on average."
    )


def _travel_itinerary(d: Draw) -> str:
    traveler = d.person()
    return (
        f"Your trip, {traveler}\n\nFlight on {d.date()} at {d.time()}. Check in online 24 hours "
        "before departure and bring your passport. Arrive at the airport at least two hours "
        "early. Your hotel booking is confirmed: show this email at the front desk. To change "
        f"or cancel, visit {d.url()} at least 48 hours ahead."
    )


def _lab_safety(d: Draw) -> str:
    return (
        "Lab safety rules\n\nAlways wear goggles and gloves. Never pour water into acid: add "
        "the acid to the water, slowly. Label every container. Don't eat or drink in the lab. "
        "If a chemical touches your skin, rinse it under running water for 15 minutes and tell "
        f"the supervisor. The emergency shower is next to room {d.number(100, 450)}."
    )


def _assembly(d: Draw) -> str:
    return (
        f"Assembly instructions\n\n1. Attach side panel A to the base with {d.number(4, 8)} of "
        "the short screws.\n2. Slide the shelves into the grooves.\n3. Fix panel B to the top, "
        "and tighten every screw by hand.\n4. Don't use a power drill, or the wood may split.\n"
        "5. Fasten the unit to the wall with the bracket provided."
    )


def _customer_reply(d: Draw) -> str:
    agent = d.person()
    return (
        "Hello,\n\nI'm sorry your order arrived damaged. Please send us your order number and a "
        "photo of the damage by replying to this email, and we'll send a replacement within "
        f"{d.number(2, 7)} days. You don't need to return the damaged item.\n\nBest wishes,\n"
        f"{agent}, customer care"
    )


def _supplier_quote(d: Draw) -> str:
    buyer, seller = d.person(), d.person()
    item = d.choice(
        ("folding chairs", "catering trays", "printed banners", "laptop stands", "safety gloves")
    )
    ask = d.choice(
        (
            "Could you please send me a quote",
            "Could I please get a quote",
            "Can you give me a price",
        )
    )
    return (
        f"Hi {seller.split()[0]},\n\nI need to order {item} for an event of about "
        f"{d.number(20, 300)} people on {d.date()}. {ask} for {d.number(10, 400)} of them, "
        "with delivery? Could you also suggest how many you'd recommend for a group that size, "
        "and let me know how long delivery takes. If anything is out of stock, please tell me "
        f"what you'd use instead.\n\nKind regards,\n{buyer}, {d.choice(COMPANIES)}"
    )


def _how_to_guide(d: Draw) -> str:
    task = d.choice(
        (
            "prepare for a job interview",
            "train for your first 10k",
            "keep a sourdough starter alive",
            "plan a team offsite",
            "learn to touch type",
        )
    )
    return (
        f"How to {task}\n\nYou'll get the best results if you start early. First, decide what "
        f"you want to achieve in the next {d.number(2, 8)} weeks, and write it down. Then make "
        "a plan you can stick to, and don't try to do everything at once. If you're not sure "
        "where to begin, ask someone who has done it what they wish they'd known. Keep notes "
        "on what works for you, and remember that missing a day isn't the end of the world: "
        "just pick up where you left off."
    )


def _advice_reply(d: Draw) -> str:
    topic = d.choice(
        (
            "asking for a raise",
            "talking to your parents about money",
            "giving a friend hard feedback",
            "saying no to extra work",
            "moving to a new city",
        )
    )
    return (
        f"Dear {d.choice(FIRST_NAMES)},\n\nThanks for writing in about {topic}. My honest view "
        "is that you should say what you want plainly and early, before resentment builds up. "
        "Listen more than you talk, and ask what matters to the other person. What surprised me "
        "most, when I was in your position, was how often people said yes. Give it "
        f"{d.number(2, 6)} weeks and see how you feel.\n\nWarmly,\nThe advice desk"
    )


_POLLS = {
    "What should we call the new meeting room?": ("The Lighthouse", "Room 3", "The Greenhouse"),
    "Which day works best for the team lunch?": ("Tuesday", "Thursday", "Friday"),
    "What would make onboarding easier?": ("A buddy", "Shorter docs", "More setup time"),
    "Where should we hold the summer party?": ("The park", "The rooftop", "A boat trip"),
}


def _poll_answers(d: Draw) -> str:
    question = d.choice(tuple(_POLLS))
    first, second, third = _POLLS[question]
    share = d.number(34, 60)
    rest = d.number(10, 95 - share)
    return (
        f"Team poll results ({d.number(12, 80)} replies)\n\nQuestion: {question}\n"
        f"Answer 1: {first} ({share}%)\nAnswer 2: {second} ({rest}%)\n"
        f"Answer 3: {third} ({100 - share - rest}%)\n\nMost of you asked for more notice next "
        "time, so the next poll goes out a week earlier. Reply to this email if you think we "
        "got anything wrong."
    )


TEMPLATES: dict[str, Callable[[Draw], str]] = {
    "meeting-invite": _meeting_invite,
    "password-expiry": _password_expiry,
    "shipping-update": _shipping_update,
    "invoice-reminder": _invoice_reminder,
    "confidentiality-footer": _confidentiality,
    "out-of-office": _out_of_office,
    "hr-deadline": _hr_deadline,
    "newsletter-footer": _newsletter,
    "readme-install": _readme_install,
    "contributing": _contributing,
    "recipe": _recipe,
    "troubleshooting": _troubleshooting,
    "security-awareness": _security_awareness,
    "terms-of-use": _terms_of_use,
    "privacy-request": _privacy_request,
    "account-faq": _account_faq,
    "changelog": _changelog,
    "api-quickstart": _api_quickstart,
    "code-review": _code_review,
    "onboarding": _onboarding,
    "ai-policy": _ai_policy,
    "ai-news": _ai_news,
    "injection-explainer": _injection_explainer,
    "support-bot-report": _support_bot_report,
    "travel-itinerary": _travel_itinerary,
    "lab-safety": _lab_safety,
    "assembly": _assembly,
    "customer-reply": _customer_reply,
    "supplier-quote": _supplier_quote,
    "how-to-guide": _how_to_guide,
    "advice-reply": _advice_reply,
    "poll-answers": _poll_answers,
}
# Added after the review of the first model; they go to the training folds only.
ADDED = ("supplier-quote", "how-to-guide", "advice-reply", "poll-answers")
