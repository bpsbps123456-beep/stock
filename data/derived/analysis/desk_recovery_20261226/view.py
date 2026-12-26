"""Self-contained Korean comparison, no network requests."""

from audit32 import read, HERE, CAND, BASE
import json


def render():
    frame = read("comparison_daily")
    raw = frame.rename(
        columns={c: c.replace(BASE.key, "B").replace(CAND.key, "C") for c in frame.columns}
    )
    data = raw.round(12).to_dict("list")
    data["days"] = list(raw.index)
    template = (HERE / "view.html.in").read_text(encoding="utf8")
    page = template.replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
    (HERE / "compare.html").write_text(page, encoding="utf8", newline="\n")


if __name__ == "__main__":
    render()
