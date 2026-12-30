"""Field number limits of the protobuf decoders (#30).

Each wrapper puts extra bytes into one kind of message, so a field with a bad
number is tried at every nesting level that has its own decoding loop.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from cta.adapters.chakra import _proto as chakra_proto
from cta.adapters.jax import _proto as jax_proto
from tests._fixtures import pb

Wrap = Callable[[bytes], bytes]
Decode = Callable[[bytes], object]

MAX_FIELD = 2**29 - 1
# The last two have the low 32 bits of fields 1 and 8.
BAD_FIELDS = [0, 2**29, 2**32 - 1, 2**32 + 1, 2**32 + 8]


def _msg(field: int, payload: bytes) -> bytes:
    return pb.field_bytes(field, payload, omit_empty=False)


def _entry(field: int, message: bytes) -> bytes:
    return _msg(field, pb.field_varint(1, 1) + _msg(2, message))


def _xplane_line(content: bytes) -> bytes:
    return _msg(3, _msg(2, b"Stream #1") + content)


def _xplane_event(content: bytes) -> bytes:
    timed = pb.field_varint(1, 1) + pb.field_varint(3, 5000)
    return _xplane_line(_msg(4, timed + content))


CHAKRA_NODE: dict[str, Wrap] = {
    "node": lambda x: x,
    "attr": lambda x: _msg(10, x),
    "storage": lambda x: _msg(11, x),
    "fs_op": lambda x: _msg(11, _msg(10, x)),
    "page_op": lambda x: _msg(11, _msg(11, x)),
    "block_op": lambda x: _msg(11, _msg(12, x)),
}

XPLANE: dict[str, Wrap] = {
    "plane": lambda x: x,
    "line": _xplane_line,
    "event": _xplane_event,
    "event_stat": lambda x: _xplane_event(_msg(4, x)),
    "event_metadata_entry": lambda x: _msg(4, x),
    "event_metadata": lambda x: _entry(4, x),
    "event_metadata_stat": lambda x: (
        _xplane_event(b"") + _entry(4, pb.field_varint(1, 1) + _msg(5, x))
    ),
    "stat_metadata_entry": lambda x: _msg(5, x),
    "stat_metadata": lambda x: _entry(5, x),
}

PERFETTO: dict[str, Wrap] = {
    "packet": lambda x: x,
    "defaults": lambda x: _msg(59, x),
    "track_event_defaults": lambda x: _msg(59, _msg(11, x)),
    "interned_data": lambda x: _msg(12, x),
    "interned_name": lambda x: _msg(12, _msg(2, x)),
    "track_descriptor": lambda x: _msg(60, x),
    "process": lambda x: _msg(60, _msg(3, x)),
    "thread": lambda x: _msg(60, _msg(4, x)),
    "track_event": lambda x: _msg(11, x),
    "annotation": lambda x: _msg(11, _msg(4, x)),
    "nested_annotation": lambda x: _msg(11, _msg(4, _msg(11, x))),
    "legacy_event": lambda x: _msg(11, _msg(6, x)),
    "chrome_bundle": lambda x: _msg(5, x),
    "chrome_event": lambda x: _msg(5, _msg(1, x)),
    "chrome_arg": lambda x: _msg(5, _msg(1, _msg(14, x))),
}


def _chakra(metadata: bytes, node: bytes) -> object:
    data = pb.delimited(metadata) + pb.delimited(node)
    return chakra_proto.parse_file(data, 0, "t.et")


def _split(content: bytes) -> object:
    splitter = jax_proto.ProtoFrameSplitter(1)
    frames = [
        frame
        for i in range(len(content))
        for frame in splitter.feed(content[i : i + 1])
    ]
    splitter.finish()
    return frames


def _nested(decode: Decode, wrap: Wrap) -> Decode:
    return lambda content: decode(wrap(content))


def _chakra_node(node: bytes) -> object:
    return _chakra(b"", node)


NESTED: list[tuple[str, Decode, dict[str, Wrap]]] = [
    ("chakra", _chakra_node, CHAKRA_NODE),
    ("xplane", jax_proto.parse_xplane, XPLANE),
    ("perfetto", jax_proto.decode_perfetto_packet, PERFETTO),
]
DECODERS: dict[str, Decode] = {
    "splitter": _split,
    "message_fields": jax_proto.message_fields,
    "chakra-metadata": lambda content: _chakra(content, b""),
} | {
    f"{name}-{level}": _nested(decode, wrap)
    for name, decode, wraps in NESTED
    for level, wrap in wraps.items()
}


@pytest.mark.parametrize("decoder", DECODERS)
@pytest.mark.parametrize("field", BAD_FIELDS)
@pytest.mark.parametrize("wire", [0, 2])
def test_a_field_number_out_of_range_is_refused(
    decoder: str, field: int, wire: int
) -> None:
    content = pb.tag(field, wire) + b"\x00"
    with pytest.raises(ValueError, match="protobuf|Chakra"):
        DECODERS[decoder](content)


@pytest.mark.parametrize("decoder", DECODERS)
def test_the_highest_field_number_is_skipped(decoder: str) -> None:
    DECODERS[decoder](pb.tag(MAX_FIELD, 0) + b"\x00")
    DECODERS[decoder](pb.tag(MAX_FIELD, 2) + b"\x03abc")


def test_a_padded_tag_is_read_as_the_field_it_encodes() -> None:
    packet = b"\xc0\x80\x80\x80\x00" + pb.encode_varint(12345)
    assert jax_proto.decode_perfetto_packet(packet) == {"timestamp": 12345}
