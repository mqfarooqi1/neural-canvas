"""The website (site/index.html), checked against the README and the code.

Every number on the page has to appear in the README, which the other tests
tie to the code, or in the file an excerpt on the page is quoted from. The two
digits at the top, marked with data-test-* attributes, have to be the held-out
images they claim to be, with the answers the trained network really gives,
and every file the page links to has to exist.
"""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest

import digit_recognizer as dr

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
PAGE = (SITE / "index.html").read_text(encoding="utf-8")
FIGURES = "visuals"  # copied next to the page when it is published (pages.yml)
SOURCES = ["README.md", "digit_recognizer.py"]  # where the page's numbers may come from

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source",
        "track", "wbr"}


class Page(HTMLParser):
    """The page's visible text, minus the elements marked data-test-*, which the
    exhibit tests check exactly, and its links to local files."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text: list[str] = []
        self.links: list[str] = []
        self._open: list[str] = []
        self._skip_below: int | None = None

    def _link(self, attrs) -> None:
        for key, value in attrs:
            if key in ("href", "src") and value and not re.match(r"[a-z]+:|#|//", value):
                self.links.append(value)

    def handle_starttag(self, tag, attrs) -> None:
        self._link(attrs)
        if tag in VOID:
            return
        self._open.append(tag)
        marked = any(key.startswith("data-test") for key, _ in attrs)
        if self._skip_below is None and (marked or tag in ("script", "style")):
            self._skip_below = len(self._open)

    def handle_startendtag(self, tag, attrs) -> None:
        self._link(attrs)

    def handle_endtag(self, tag) -> None:
        if tag not in self._open:
            return
        while self._open:
            top = self._open.pop()
            if self._skip_below is not None and len(self._open) < self._skip_below:
                self._skip_below = None
            if top == tag:
                break

    def handle_data(self, data) -> None:
        if self._skip_below is None:
            self.text.append(data)


@pytest.fixture(scope="module")
def page() -> Page:
    p = Page()
    p.feed(PAGE)
    return p


def text_of(fragment: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", fragment))


def test_every_number_on_the_page_is_in_the_readme(page: Page) -> None:
    allowed: set[str] = set()
    for name in SOURCES:
        allowed |= set(NUMBER.findall((ROOT / name).read_text(encoding="utf-8")))
    shown = set(NUMBER.findall(" ".join(page.text)))
    assert sorted(shown - allowed) == []


def test_every_local_link_resolves(page: Page) -> None:
    assert page.links
    for ref in page.links:
        path = ref.split("#")[0].split("?")[0]
        if path:
            target = ROOT / path if path.startswith(FIGURES + "/") else SITE / path
            assert target.is_file(), ref


def test_the_link_preview_image_is_the_size_platforms_expect() -> None:
    from PIL import Image

    with Image.open(SITE / "og.png") as im:
        assert im.size == (1200, 630)


@pytest.fixture(scope="module")
def trained() -> dict:
    return dr.train(log=lambda *args, **kwargs: None)


def test_the_digits_are_the_held_out_images_they_claim_to_be(trained: dict) -> None:
    X, y = trained["X_test"], trained["y_test"]
    svgs = re.findall(r'<svg class="(big|small)"[^>]*data-test-index="(\d+)" '
                      r'data-test-truth="(\d+)">(.*?)</svg>', PAGE, re.S)
    assert [size for size, *_ in svgs] == ["big", "small"]
    for size, index, truth, body in svgs:
        i = int(index)
        assert y[i] == int(truth)
        shown = np.zeros(64)
        for col, row, ink in re.findall(r'<rect class="px" x="(\d+)" y="(\d+)" width="10" '
                                        r'height="10" fill-opacity="([\d.]+)"/>', body):
            shown[int(row) // 10 * 8 + int(col) // 10] = float(ink) * 16
        np.testing.assert_allclose(shown, X[i] * 16)
        if size == "big":
            printed = [int(n) for n in re.findall(r'<text class="n(?: on)?"[^>]*>(\d+)</text>',
                                                 body)]
            assert printed == [int(v) for v in np.rint(X[i] * 16)]


def test_the_answers_are_the_network_s(trained: dict) -> None:
    X, net = trained["X_test"], trained["net"]
    answers = re.findall(r'<p class="answer" data-test-prediction="(\d+)">(\d)</p>', PAGE)
    assert len(answers) == 2
    for index, answer in answers:
        assert int(net.predict(X[int(index)][None, :])[0]) == int(answer)
