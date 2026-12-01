"""Render an executed notebook as one self-contained reading page.

    python -m formal.warpdrive.experiments.render_walkthrough NOTEBOOK OUTPUT.html

The page shows the outputs saved in the notebook; nothing is executed. It loads nothing from
the network: styles and local images are embedded, and the notebook itself is embedded behind
the download link. Needs nbconvert, which the notebook environment already provides.

What the notebook controls:

- The first cell is Markdown and opens with the page title as a level-one heading. A paragraph
  directly below it becomes the standfirst.
- A code cell tagged "setup" has its source folded; one tagged "collapse-output" has its
  output folded. Other long outputs scroll inside a bounded block.
- A Markdown image with a title, such as ![alt](figure.svg "Caption"), gets that caption.
- Relative links are read from the notebook's directory and rewritten for the output's. A
  link to a missing file or heading fails the build, as does anything that loads a remote
  resource or runs a script.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import re
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import nbformat
from bs4 import BeautifulSoup, Tag
from nbconvert import HTMLExporter
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.token import Keyword, Name
from traitlets.config import Config

from .notebook_lean import lean_source

TEMPLATE = Path(__file__).with_suffix(".html.j2")


class RenderError(ValueError):
    """The notebook cannot become a correct offline page."""


def text_line_count(outputs: list[nbformat.NotebookNode]) -> int:
    """Lines of text a code cell printed, across streams, plain results and tracebacks."""
    texts = []
    for output in outputs:
        match output.output_type:
            case "stream":
                texts.append(output.text)
            case "error":
                texts.extend(output.traceback)
            case _:
                texts.append(output.data.get("text/plain", ""))
    return sum(len(text.splitlines()) for text in texts)


def highlight_lean(source: str) -> str:
    """Lex real Lean, preserving symbols, spacing and HTML escaping for the reading page."""
    lexer = get_lexer_by_name("lean4")
    lexer.add_filter(
        "highlight",
        names=["Nat", "Bool", "Int", "List", "Copy", "Phase", "Prop"],
        tokentype=Keyword.Type,
    )
    lexer.add_filter(
        "highlight",
        names=re.findall(r"^(?:theorem|def|abbrev)\s+(\w+)", source, re.MULTILINE),
        tokentype=Name.Function,
    )
    return highlight(source, lexer, HtmlFormatter(nowrap=True)).rstrip("\n")


def saved_lean(cell: nbformat.NotebookNode) -> dict:
    """Only label a cell checked if the current source matches a successful saved run."""
    head, _, body = cell.source.partition("\n")
    if len(cell.outputs) != 1 or "warpdrive_lean" not in cell.outputs[0].get("metadata", {}):
        raise RenderError("missing Lean result: run the notebook before rendering")
    output = cell.outputs[0]
    receipt = output.metadata.warpdrive_lean
    names = head.split()[1:]
    if set(names) != set(receipt.inputs):
        raise RenderError("Lean inputs changed: rerun the notebook")
    inputs = {name: receipt.inputs[name] for name in names}
    source = lean_source(body, inputs)
    if hashlib.sha256(source.encode()).hexdigest() != receipt.sha256:
        raise RenderError("Lean source changed: rerun the notebook")
    # Lean comments mark reading sections without changing the file Lean checked.
    pieces = re.split(r"^-- ## (.+)\n", source, flags=re.MULTILINE)
    sections = [("Code", pieces[0]), *zip(pieces[1::2], pieces[2::2], strict=True)]
    blocks = []
    for label, code in sections:
        if not code.strip():
            continue
        kind = label.split(":", 1)[0].lower()
        blocks.append((kind, label, code.strip(), kind in {"definitions", "inspection"}))
    return {"blocks": blocks, "messages": output.data["text/plain"], "inputs": inputs}


def page_facts(nb: nbformat.NotebookNode) -> list[str]:
    cells = sum(cell.cell_type == "code" for cell in nb.cells)
    facts = [f"{cells} code cell{'' if cells == 1 else 's'}", "saved outputs"]
    language = nb.metadata.get("language_info", {})
    if "name" in language:
        facts.append(f"{language['name'].capitalize()} {language.get('version', '')}".strip())
    return facts


def relative_url(target: Path, base: Path) -> str:
    return quote(Path(os.path.relpath(target, base)).as_posix())


def heading_text(heading: Tag) -> str:
    return " ".join(heading.get_text().split())


def promote_title(soup: BeautifulSoup) -> None:
    """Move the opening heading and its standfirst into the page header."""
    opening = soup.select_one("article > .nb-prose:first-child > h1:first-child")
    if opening is None:
        raise RenderError("the first cell must be Markdown that opens with a '# Title' heading")
    standfirst = opening.find_next_sibling()
    anchor = opening.select_one(".anchor-link")
    if anchor is not None:
        anchor.decompose()
    opening.attrs.pop("id", None)
    soup.title.string = heading_text(opening)
    hero = soup.select_one(".hero")
    hero.insert(0, opening.extract())
    if isinstance(standfirst, Tag) and standfirst.name == "p":
        standfirst["class"] = "dek"
        opening.insert_after(standfirst.extract())


def frame_prose(soup: BeautifulSoup) -> None:
    """Caption titled images, let wide tables scroll, and make code blocks keyboard-scrollable."""
    for image in soup.select("article p > img[title]:only-child"):
        paragraph = image.parent
        if paragraph.get_text(strip=True):
            continue
        caption = soup.new_tag("figcaption")
        caption.string = image.attrs.pop("title")
        paragraph.name = "figure"
        paragraph.append(caption)
    for table in soup.select("article table"):
        table.wrap(soup.new_tag("div", attrs={"class": "table-scroll", "tabindex": "0"}))
    for block in soup.select("article pre"):
        block["tabindex"] = "0"


def fill_contents(soup: BeautifulSoup) -> None:
    headings = soup.select("article :is(h1, h2, h3)[id]")
    if not headings:
        soup.select_one(".toc").decompose()
        return
    top = min(int(heading.name[1]) for heading in headings)
    entries = soup.select_one(".toc ul")
    for heading in headings:
        anchor = heading.select_one(".anchor-link")
        label = heading_text(heading).removesuffix(anchor.get_text())
        anchor["aria-label"] = f"Link to “{label}”"
        link = soup.new_tag("a", href=f"#{heading['id']}")
        link.string = label
        entry = soup.new_tag("li", style=f"--depth: {int(heading.name[1]) - top}")
        entry.append(link)
        entries.append(entry)


def resolve_references(soup: BeautifulSoup, source_dir: Path, output_dir: Path) -> None:
    """Re-root the notebook's relative links at the output and reject what would not work."""
    article = soup.select_one("article")
    ids = {tag["id"] for tag in soup.select("[id]")}
    problems = [f"<{tag.name}> in the article" for tag in article.select("script, iframe")]
    for tag in article.select("[href], [src]"):
        attribute = "href" if tag.has_attr("href") else "src"
        reference = tag[attribute]
        url = urlsplit(reference)
        if url.scheme or url.netloc:
            if tag.name != "a" and url.scheme != "data":
                problems.append(f"remote resource {reference}")
        elif url.path:
            target = source_dir / unquote(url.path)
            if target.exists():
                tag[attribute] = urlunsplit(url._replace(path=relative_url(target, output_dir)))
            else:
                problems.append(f"missing file {reference}")
        elif url.fragment and not {url.fragment, unquote(url.fragment)} & ids:
            problems.append(f"missing heading {reference}")
    if problems:
        raise RenderError("cannot render an offline page:\n  " + "\n  ".join(problems))


def render(notebook: Path, output: Path) -> str:
    """The page for `notebook`, with links that resolve from `output`'s directory."""
    notebook, output = notebook.resolve(), output.resolve()
    exporter = HTMLExporter(
        config=Config({"CoalesceStreamsPreprocessor": {"enabled": True}}),
        template_name="classic",
        template_file=str(TEMPLATE),
        embed_images=True,
        filters={
            "text_line_count": text_line_count,
            "saved_lean": saved_lean,
            "highlight_lean": highlight_lean,
        },
    )
    nb = nbformat.read(notebook, as_version=4)
    encoded = base64.b64encode(notebook.read_bytes()).decode("ascii")
    resources = {
        "metadata": {"name": notebook.stem, "path": str(notebook.parent)},
        "walkthrough": {
            "notebook_name": notebook.name,
            "notebook_href": relative_url(notebook, output.parent),
            "download_href": f"data:application/x-ipynb+json;base64,{encoded}",
            "facts": page_facts(nb),
        },
    }
    html, _ = exporter.from_notebook_node(nb, resources)
    soup = BeautifulSoup(html, "html.parser")
    promote_title(soup)
    frame_prose(soup)
    fill_contents(soup)
    resolve_references(soup, notebook.parent, output.parent)
    return str(soup)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("notebook", type=Path, help="executed .ipynb to render")
    parser.add_argument("output", type=Path, help="HTML file to write")
    args = parser.parse_args()
    try:
        page = render(args.notebook, args.output)
    except RenderError as error:
        raise SystemExit(f"{args.notebook}: {error}") from error
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding="utf-8")
    print(f"wrote {args.output} ({len(page.encode()):,} bytes)")


if __name__ == "__main__":
    main()
