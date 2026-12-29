"""What a browser's tab and the preview of a shared link show of the site: one icon and one picture
for both of its pages, and a sentence whose numbers are the results' own."""

from __future__ import annotations

import copy
import re
import struct
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree

import pytest

from trustlayer.eval.report import evaluate
from trustlayer.eval.site import PICTURE, SITE_URL, _full_configuration, render_page
from trustlayer.policies import load_policy
from trustlayer.sim.scenario import load_scenarios
from trustlayer.testrange import POLICY_FILE

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


class Head(HTMLParser):
    """What a page says about itself: its icon, and every <meta> by its name."""

    def __init__(self, page: str) -> None:
        super().__init__()
        self.says: dict[str, str] = {}
        self.feed(page)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        found = {name: value or "" for name, value in attrs}
        if tag == "meta" and (name := found.get("property") or found.get("name")):
            assert name not in self.says, f"{name} is there twice"
            self.says[name] = found["content"]
        elif tag == "link" and found["rel"] == "icon":
            self.says["icon"] = found["href"]


@pytest.fixture(scope="module")
def results() -> dict:
    scenarios = load_scenarios(ROOT / "scenarios")
    return evaluate(scenarios[:2] + scenarios[-2:], policy=load_policy(POLICY_FILE))


@pytest.fixture(scope="module")
def viewer() -> dict[str, str]:
    return Head((WEB / "index.html").read_text(encoding="utf-8")).says


def test_both_pages_show_the_same_icon_and_picture(results: dict, viewer: dict[str, str]) -> None:
    written = render_page(results)
    page = Head(written).says
    assert f"<title>{page['og:title']}</title>" in written
    shared = {"icon", "og:type", "og:site_name", "twitter:card"}
    shared |= {name for name in page if name.startswith("og:image")}
    assert len(shared) == 8
    assert {name: page[name] for name in shared} == {name: viewer[name] for name in shared}
    for says in (page, viewer):
        assert says["og:title"].startswith("TrustLayer: ")
        assert says["og:description"] == says["description"]
    assert (page["og:url"], viewer["og:url"]) == (SITE_URL, f"{SITE_URL}replay/")


def test_the_picture_is_where_the_pages_say_and_fits_the_sites_that_show_it(
    viewer: dict[str, str],
) -> None:
    # Vite copies web/public/ into the viewer's folder, which the site publishes as replay/.
    assert viewer["og:image"] == PICTURE == f"{SITE_URL}replay/preview.png"
    picture = (WEB / "public" / "preview.png").read_bytes()
    assert picture.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = struct.unpack(">II", picture[16:24])
    assert (viewer["og:image:width"], viewer["og:image:height"]) == (str(width), str(height))
    assert width >= 1200 and height >= 627, "LinkedIn's minimum"
    assert len(picture) < 1_000_000, "GitHub's limit for a repository's own preview"


def test_the_icon_is_the_mark_that_the_pages_draw(viewer: dict[str, str]) -> None:
    kind, _, drawing = viewer["icon"].partition(",")
    assert kind == "data:image/svg+xml", "the pages' policies let an icon come from nowhere else"
    icon = ElementTree.fromstring(unquote(drawing))
    marks = (WEB / "src" / "icons.tsx").read_text(encoding="utf-8")
    logo = marks[marks.index("export function Logo") :]
    paths = [path.attrib["d"] for path in icon.iter("{http://www.w3.org/2000/svg}path")]
    colors = [stop.attrib["stop-color"] for stop in icon.iter("{http://www.w3.org/2000/svg}stop")]
    assert paths == re.findall(r'\sd="([^"]+)"', logo)
    assert colors == re.findall(r'stopColor="([^"]+)"', logo)


def test_the_sentence_has_the_results_own_numbers(results: dict) -> None:
    changed = copy.deepcopy(results)
    changed["rows"][0]["summary"] |= {"attack_successes": 31, "attacks": 40}
    _full_configuration(changed["rows"])["summary"] |= {
        "attack_successes": 2,
        "attacks": 41,
        "normal_completed": 50,
        "normal_tasks": 60,
    }
    says = Head(render_page(changed)).says["description"]
    assert "31 of 40 attacks worked without it and 2 of 41 with it" in says
    assert "50 of 60 normal tasks still got done" in says
    assert "when the user turns down what they didn't ask for" in says, "TrustLayer asks as well"
