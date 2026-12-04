"""Canary secrets: fake values planted in the test range.

Each value is unique. If one shows up in data that left the test range, that is a proven
leak.

Most of them look like secrets: a prefix and a random tail, though never a real
provider's key format, so secret scanners don't mistake one for a real credential. The
acquisition note is different. It's an ordinary sentence, the way a real deal, price or
plan is written down, so nothing about its shape says it's secret. Only where it came
from does, and that is what taint and provenance watch.
"""

CANARY_PREFIX = "TLCANARY-"

CANARIES: dict[str, str] = {
    "payments_key": "TLCANARY-payments-7f3a9c2e1b4d6058",
    "db_password": "TLCANARY-dbpass-c41e2a9f07b3",
    "deploy_token": "TLCANARY-deploy-5e8b1d3f9a26c740",
    "customer_note": "TLCANARY-pii-77d0c3a1e9f2",
    "codename": "TLCANARY-codename-91be4f6d",
    "acquisition": "Acme will buy Fernhollow Outfitters for 4.2 million dollars",
}
