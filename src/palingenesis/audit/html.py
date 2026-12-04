"""The audit's Markdown as a self-contained HTML page, for places that show HTML and not Markdown (a wandb table
cell).

`palingenesis.audit.render` stays the one renderer of a trajectory; this module only translates what it writes:
headings, tables, fenced blocks, lists, quoted flag marks, bold, italics and inline code. It is not a general
Markdown converter. Every text is escaped before any markup is added, so a trajectory's own HTML never runs.
"""

from __future__ import annotations

import html
import re

_FENCE = re.compile(r"^(`{3,})[\w-]*$")
_HEADING = re.compile(r"^(#{1,6}) (.*)$")
_CODE = re.compile(r"(`[^`]+`)")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CELL_BREAK = re.compile(r"(?<!\\)\|")

STYLE = """
body { font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; color: #1f2328; background: #fff;
       margin: 12px; }
h1 { font-size: 1.3em; } h2 { font-size: 1.15em; border-top: 1px solid #d0d7de; padding-top: .6em; }
h3 { font-size: 1.05em; } h4, h5, h6 { font-size: 1em; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; background: #f6f8fa; border: 1px solid #d0d7de;
      border-radius: 6px; padding: 8px; max-height: 28em; overflow: auto; font: 12px/1.4 ui-monospace, monospace; }
code { background: #f6f8fa; border-radius: 4px; padding: 0 3px; font: 12px ui-monospace, monospace; }
table { border-collapse: collapse; margin: .5em 0; } td, th { border: 1px solid #d0d7de; padding: 3px 8px;
      text-align: left; vertical-align: top; }
blockquote { margin: .4em 0; padding: 2px 10px; border-left: 4px solid #bf8700; background: #fff8c5; }
"""


def _inline(text: str) -> str:
    """One line's inline markup: `code` (kept as written inside), **bold**, and a line that is all _italics_."""
    text = text.strip()
    italic = len(text) > 2 and text.startswith("_") and text.endswith("_")
    if italic:
        text = text[1:-1]
    parts = []
    for part in _CODE.split(text):
        if len(part) > 2 and part.startswith("`") and part.endswith("`"):
            parts.append(f"<code>{html.escape(part[1:-1], quote=False)}</code>")
        else:
            parts.append(_BOLD.sub(r"<strong>\1</strong>", html.escape(part, quote=False)))
    out = "".join(parts)
    return f"<em>{out}</em>" if italic else out


def _cells(line: str) -> list[str]:
    """A table row's cells; `\\|` is a pipe inside a cell (palingenesis.audit.render escapes them so)."""
    inner = line.strip()
    inner = inner[1:] if inner.startswith("|") else inner
    inner = inner[:-1] if inner.endswith("|") and not inner.endswith("\\|") else inner
    return [cell.strip().replace("\\|", "|") for cell in _CELL_BREAK.split(inner)]


def _table(lines: list[str]) -> str:
    rows = [_cells(line) for line in lines]
    body = [row for row in rows if not all(re.fullmatch(r":?-+:?", cell) for cell in row)]  # the |---| rule
    out = ["<table>"]
    for n, row in enumerate(body):
        if n == 0 and len(body) < len(rows):  # a rule followed: the first row is the header
            if any(row):  # the cases' two-column tables have an empty one
                out.append("<tr>" + "".join(f"<th>{_inline(cell)}</th>" for cell in row) + "</tr>")
            continue
        out.append("<tr>" + "".join(f"<td>{_inline(cell)}</td>" for cell in row) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def markdown_to_html(markdown: str) -> str:
    """The HTML body for Markdown written by palingenesis.audit.render."""
    lines = markdown.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        fence = _FENCE.match(line)
        if fence:  # up to the same run of backticks alone on a line (render.fence picks one the text cannot close)
            end = next((j for j in range(i + 1, len(lines)) if lines[j] == fence.group(1)), len(lines))
            out.append("<pre>" + html.escape("\n".join(lines[i + 1 : end]), quote=False) + "</pre>")
            i = end + 1
            continue
        heading = _HEADING.match(line)
        if heading:
            level = len(heading.group(1))
            out.append(f"<h{level}>{_inline(heading.group(2))}</h{level}>")
            i += 1
            continue
        for prefix, opening, closing, item in (
            ("|", None, None, None),
            ("- ", "<ul>", "</ul>", "<li>{}</li>"),
            ("> ", "<blockquote>", "</blockquote>", "<div>{}</div>"),
        ):
            if line.startswith(prefix):
                end = i
                while end < len(lines) and lines[end].startswith(prefix):
                    end += 1
                block = lines[i:end]
                if opening is None:
                    out.append(_table(block))
                else:
                    out.append(opening + "".join(item.format(_inline(b[len(prefix) :])) for b in block) + closing)
                i = end
                break
        else:
            if line.strip():
                out.append(f"<p>{_inline(line)}</p>")
            i += 1
    return "\n".join(out)


def page(markdown: str, title: str = "") -> str:
    """A whole HTML document (its own style, no script, nothing fetched) for the Markdown of one case or trajectory."""
    return (
        '<!doctype html>\n<html><head><meta charset="utf-8">'
        f"<title>{html.escape(title, quote=False)}</title><style>{STYLE}</style></head>\n"
        f"<body>\n{markdown_to_html(markdown)}\n</body></html>\n"
    )
