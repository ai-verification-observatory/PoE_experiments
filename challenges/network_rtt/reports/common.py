"""Standard-library readers, pooled statistics and Markdown checks for RTT reports."""

import csv
import re


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def quantile(counts, percent):
    """Nearest rank on integer counts, without expanding the sample."""
    rank = (sum(counts.values()) * percent + 99) // 100
    require(rank > 0, "empty distribution or invalid rank")
    for value, count in sorted(counts.items()):
        rank -= count
        if rank <= 0:
            return value
    raise ValueError("rank outside distribution")


def us(ns):
    return "—" if ns == "" else f"{int(ns) / 1000:,.3f}"


def table(header, rows):
    fields = header.split("|") if isinstance(header, str) else header
    lines = [fields, ["---"] + ["---:"] * (len(fields) - 1)]
    for row in rows:
        require(len(row) == len(fields), "table column count")
        lines.append(row)
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def check_reports(parts, paths):
    """Check that each generated section occurs exactly once across these reports."""
    remaining = dict(parts)
    for path in paths:
        doc = path.read_text()
        markers = re.findall(r"<!-- (/?[a-z]+) -->", doc)
        require(markers and len(markers) % 2 == 0, f"{path.name} has missing markers")
        for key, end in zip(markers[::2], markers[1::2]):
            require(
                end == "/" + key and key in remaining,
                f"{path.name} unexpected marker {key}",
            )
            expected = f"<!-- {key} -->\n\n{remaining.pop(key)}\n\n<!-- /{key} -->"
            require(expected in doc, f"{path.name} section {key} differs from the rows")
    require(not remaining, f"unpublished sections {sorted(remaining)}")
