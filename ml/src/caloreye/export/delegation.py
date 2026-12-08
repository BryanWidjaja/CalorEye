import operator

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge_transform_and_lower

DELEGATE_CALL_NAME = "executorch_call_delegate"
SELECTOR_NAME = "getitem"
PORTABLE_SELECTOR_NAME = "getitem_portable"
CALL_FUNCTION_KIND = "call_function"
ALLOWED_NON_DELEGATED = frozenset({SELECTOR_NAME})
STACK_LINES_KEPT = 2

def get_graph_module(program) -> torch.fx.GraphModule:
    if hasattr(program, "exported_program"):
        return program.exported_program().graph_module

    if hasattr(program, "graph_module"):
        return program.graph_module

    return program

def read_operator_name(node: torch.fx.Node) -> str:
    name = getattr(node.target, "__name__", None)

    if name is None:
        return str(node.target)

    return name

def is_delegate_call(node) -> bool:
    if not isinstance(node, torch.fx.Node):
        return False

    if node.op != CALL_FUNCTION_KIND:
        return False

    return read_operator_name(node) == DELEGATE_CALL_NAME

def classify_node(node: torch.fx.Node) -> str | None:
    if node.op != CALL_FUNCTION_KIND:
        return None

    name = read_operator_name(node)

    if name == DELEGATE_CALL_NAME:
        return None

    if node.target is not operator.getitem:
        return name

    if is_delegate_call(node.args[0]):
        return SELECTOR_NAME

    return PORTABLE_SELECTOR_NAME

def count_non_delegated(program) -> dict:
    graph_module = get_graph_module(program)
    by_op = {}
    delegate_subgraphs = 0

    for node in graph_module.graph.nodes:
        if is_delegate_call(node):
            delegate_subgraphs += 1

        name = classify_node(node)

        if name is None:
            continue

        by_op[name] = by_op.get(name, 0) + 1

    return {
        "by_op": by_op,
        "non_delegated_total": sum(by_op.values()),
        "delegate_subgraphs": delegate_subgraphs
    }

def read_source_lines(node: torch.fx.Node) -> list[str]:
    stack_trace = node.meta.get("stack_trace", "")

    if not stack_trace:
        return []

    lines = stack_trace.strip().splitlines()

    return [line.strip() for line in lines[-STACK_LINES_KEPT:]]

def list_non_delegated_nodes(program) -> list[dict]:
    graph_module = get_graph_module(program)
    records = []

    for node in graph_module.graph.nodes:
        name = classify_node(node)

        if name is None or name == SELECTOR_NAME:
            continue

        module_stack = node.meta.get("nn_module_stack", {})
        module_path = None

        if module_stack:
            module_path = list(module_stack.values())[-1][0]

        records.append(
            {
                "op": name,
                "node": node.name,
                "module": module_path,
                "source": read_source_lines(node)
            }
        )

    return records

def assert_fully_delegated(report: dict, allowed_ops=ALLOWED_NON_DELEGATED) -> None:
    offending = {}

    for name, count in report["by_op"].items():
        if name not in allowed_ops:
            offending[name] = count

    if offending:
        raise AssertionError(
            f"expected every compute node inside XNNPACK delegates, found {offending} "
            f"outside them across {report['delegate_subgraphs']} delegate subgraphs"
        )

def lower_to_edge(model: torch.nn.Module, example_inputs: tuple):
    exported = torch.export.export(model, example_inputs)

    return to_edge_transform_and_lower(exported, partitioner=[XnnpackPartitioner()])
