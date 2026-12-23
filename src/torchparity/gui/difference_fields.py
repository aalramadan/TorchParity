import re

FIELDS = ("count", "total", "index", "uncompiled", "compiled", "float64", "error", "allowed")

_COUNTED = re.compile(r"(\d+) of (\d+) (?:elements|zeros)")
_INDEX = re.compile(r"; at (\([^)]*\)) ")
_VALUES = re.compile(r"uncompiled (?:on |has )?(.*?), compiled (?:on |has )?(.*?)(?=, float64 |; |$)", re.DOTALL)
_FLOAT64 = re.compile(r", float64 ([^;,]+)")
_ERROR = re.compile(r"(?:^|; )error ([^,;]+)")
_ALLOWED = re.compile(r", allowed ([^,;]+)")


def detail_fields(detail: str) -> dict:
    """Return the fields that the text of a difference names, each None where the text lacks it."""
    fields: dict = dict.fromkeys(FIELDS)
    counted = _COUNTED.match(detail)
    if counted:
        fields["count"], fields["total"] = int(counted.group(1)), int(counted.group(2))
    for name, pattern in (("index", _INDEX), ("float64", _FLOAT64), ("error", _ERROR), ("allowed", _ALLOWED)):
        found = pattern.search(detail)
        if found:
            fields[name] = found.group(1).strip()
    values = _VALUES.search(detail)
    if values:
        fields["uncompiled"], fields["compiled"] = values.group(1), values.group(2)
    return fields


def difference_fields(mismatch: dict) -> dict:
    """Return a difference with every field of FIELDS, read from its own fields or else from its text.

    The key `source` says which: "fields" for a verdict that carries them, "detail" for an older one.
    """
    given = any(mismatch.get(name) is not None for name in FIELDS)
    fields = {name: mismatch.get(name) for name in FIELDS} if given else detail_fields(mismatch.get("detail", ""))
    return {
        "path": mismatch.get("path", ""),
        "kind": mismatch.get("kind", ""),
        "severity": mismatch.get("severity", ""),
        "detail": mismatch.get("detail", ""),
        "dtype": mismatch.get("dtype"),
        **fields,
        "source": "fields" if given else "detail",
    }
