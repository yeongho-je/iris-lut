"""Dependency-free ONNX ModelProto (IR v8, opset 17) serializer for `iris_lut`."""

from __future__ import annotations

import struct
from typing import Iterable, Sequence

import numpy as np

FLOAT = 1
INT32 = 6
INT64 = 7
BOOL = 9
DOUBLE = 11

ATTR_FLOAT = 1
ATTR_INT = 2
ATTR_STRING = 3
ATTR_TENSOR = 4
ATTR_FLOATS = 6
ATTR_INTS = 7

_NP_TO_ONNX = {
    np.dtype("float32"): FLOAT,
    np.dtype("int32"): INT32,
    np.dtype("int64"): INT64,
    np.dtype("bool"): BOOL,
    np.dtype("float64"): DOUBLE,
}


def _varint(value: int) -> bytes:
    if value < 0:
        value += 1 << 64
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _tag(field_num: int, wire_type: int) -> bytes:
    return _varint((field_num << 3) | wire_type)


def _field_varint(field_num: int, value: int) -> bytes:
    return _tag(field_num, 0) + _varint(value)


def _field_f32(field_num: int, value: float) -> bytes:
    return _tag(field_num, 5) + struct.pack("<f", float(value))


def _field_bytes(field_num: int, payload: bytes) -> bytes:
    return _tag(field_num, 2) + _varint(len(payload)) + payload


def _field_str(field_num: int, text: str) -> bytes:
    return _field_bytes(field_num, text.encode("utf-8"))


def tensor_proto(name: str, array: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(array)
    if arr.dtype not in _NP_TO_ONNX:
        arr = arr.astype(np.float32)
    dtype = _NP_TO_ONNX[arr.dtype]
    le_dtype = arr.dtype.newbyteorder("<") if arr.dtype.itemsize > 1 else arr.dtype
    raw = arr.astype(le_dtype, copy=False).tobytes()
    parts = [_field_varint(1, int(d)) for d in arr.shape]
    parts.append(_field_varint(2, dtype))
    if name:
        parts.append(_field_str(8, name))
    parts.append(_field_bytes(9, raw))
    return b"".join(parts)


def value_info_proto(name: str, elem_type: int, shape: Sequence[int | str]) -> bytes:
    dims = []
    for d in shape:
        if isinstance(d, str):
            dims.append(_field_bytes(1, _field_str(2, d)))
        else:
            dims.append(_field_bytes(1, _field_varint(1, int(d))))
    shape_proto = b"".join(dims)
    tensor_type = _field_varint(1, elem_type) + _field_bytes(2, shape_proto)
    type_proto = _field_bytes(1, tensor_type)
    return _field_str(1, name) + _field_bytes(2, type_proto)


def attr_proto(name: str, value: object) -> bytes:
    parts = [_field_str(1, name)]
    if isinstance(value, float):
        parts.append(_field_f32(2, value))
        parts.append(_field_varint(20, ATTR_FLOAT))
    elif isinstance(value, int):
        parts.append(_field_varint(3, value))
        parts.append(_field_varint(20, ATTR_INT))
    elif isinstance(value, str):
        parts.append(_field_bytes(4, value.encode("utf-8")))
        parts.append(_field_varint(20, ATTR_STRING))
    elif isinstance(value, np.ndarray):
        parts.append(_field_bytes(5, tensor_proto("", value)))
        parts.append(_field_varint(20, ATTR_TENSOR))
    elif isinstance(value, (list, tuple)):
        if all(isinstance(v, int) for v in value):
            for v in value:
                parts.append(_field_varint(8, int(v)))
            parts.append(_field_varint(20, ATTR_INTS))
        else:
            for v in value:
                parts.append(_field_f32(7, float(v)))
            parts.append(_field_varint(20, ATTR_FLOATS))
    else:
        raise TypeError(f"Unsupported ONNX attribute type: {name}={type(value)}")
    return b"".join(parts)


def node_proto(
    op_type: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    *,
    name: str = "",
    **attrs: object,
) -> bytes:
    parts = [_field_str(1, x) for x in inputs]
    parts += [_field_str(2, y) for y in outputs]
    if name:
        parts.append(_field_str(3, name))
    parts.append(_field_str(4, op_type))
    for k, v in attrs.items():
        parts.append(_field_bytes(5, attr_proto(k, v)))
    return b"".join(parts)


def model_proto(
    graph_name: str,
    *,
    inputs: Sequence[bytes],
    outputs: Sequence[bytes],
    nodes: Sequence[bytes],
    initializers: Iterable[tuple[str, np.ndarray]] = (),
    opset: int = 17,
    ir_version: int = 8,
    producer: str = "iris-lut",
) -> bytes:
    graph_parts = [_field_bytes(1, n) for n in nodes]
    graph_parts.append(_field_str(2, graph_name))
    for init_name, arr in initializers:
        graph_parts.append(_field_bytes(5, tensor_proto(init_name, arr)))
    for inp in inputs:
        graph_parts.append(_field_bytes(11, inp))
    for out in outputs:
        graph_parts.append(_field_bytes(12, out))
    opset_proto = _field_str(1, "") + _field_varint(2, opset)
    return b"".join([
        _field_varint(1, ir_version),
        _field_str(2, producer),
        _field_str(3, "1.0"),
        _field_bytes(7, b"".join(graph_parts)),
        _field_bytes(8, opset_proto),
    ])
