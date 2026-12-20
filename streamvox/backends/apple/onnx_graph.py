"""用于固定版本 ONNX 图的局部改写。无需安装模型导出器。"""

from __future__ import annotations

from functools import cache


@cache
def model_type():
    """只声明需要读取或修改的 ONNX 字段。protobuf 原样保留其他字段和外部权重引用。"""
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    schema = descriptor_pb2.FileDescriptorProto(name="streamvox_onnx.proto", syntax="proto2")
    field = descriptor_pb2.FieldDescriptorProto

    def message(name, *fields):
        descriptor = schema.message_type.add(name=name)
        for number, key, kind, repeated in fields:
            item = descriptor.field.add(name=key, number=number)
            item.label = field.LABEL_REPEATED if repeated else field.LABEL_OPTIONAL
            if isinstance(kind, str):
                item.type = field.TYPE_MESSAGE
                item.type_name = kind
            else:
                item.type = kind

    # 与 ONNX 的 ModelProto、GraphProto、NodeProto 和 ValueInfoProto 的字段号一致。
    message("Dim", (1, "value", field.TYPE_INT64, False), (2, "symbol", field.TYPE_STRING, False))
    message("Shape", (1, "dim", "Dim", True))
    message("Tensor", (1, "elem_type", field.TYPE_INT32, False), (2, "shape", "Shape", False))
    message("Type", (1, "tensor", "Tensor", False))
    message("Value", (1, "name", field.TYPE_STRING, False), (2, "type", "Type", False))
    message(
        "Node",
        (1, "input", field.TYPE_STRING, True),
        (2, "output", field.TYPE_STRING, True),
        (4, "op_type", field.TYPE_STRING, False),
        (7, "domain", field.TYPE_STRING, False),
    )
    message("Entry", (1, "key", field.TYPE_STRING, False), (2, "value", field.TYPE_STRING, False))
    message(
        "Initializer",
        (1, "dims", field.TYPE_INT64, True),
        (2, "data_type", field.TYPE_INT32, False),
        (8, "name", field.TYPE_STRING, False),
        (9, "raw_data", field.TYPE_BYTES, False),
        (13, "external_data", "Entry", True),
        (14, "data_location", field.TYPE_INT32, False),
    )
    message(
        "Graph",
        (1, "node", "Node", True),
        (5, "initializer", "Initializer", True),
        (11, "input", "Value", True),
        (12, "output", "Value", True),
    )
    message("OpSet", (1, "domain", field.TYPE_STRING, False), (2, "version", field.TYPE_INT64, False))
    message("Model", (7, "graph", "Graph", False), (8, "opset_import", "OpSet", True))
    pool = descriptor_pool.DescriptorPool()
    pool.Add(schema)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("Model"))
