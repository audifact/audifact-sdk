"""One JSON serializer for signed request bodies."""

import json


def canonical_json(obj) -> bytes:
    """Sorted keys, compact separators, raw UTF-8 characters.

    These are the bytes a caller signs and the bytes it sends.
    """
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
