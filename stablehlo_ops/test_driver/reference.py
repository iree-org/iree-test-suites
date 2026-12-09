"""Run eval_module on the mlir functions to invoke the stablehlo interpreter
and get reference outputs
"""

from pathlib import Path
import numpy as np

from mlir import ir
from mlir.dialects import func, stablehlo


def wrap_replicas(module: ir.Module, worker: func.FuncOp, replicas: int) -> None:
    """Evaluate the worker on each replica and return replica zero's outputs."""
    inputs = list(worker.type.inputs)
    outputs = list(worker.type.results)
    with ir.Location.unknown(), ir.InsertionPoint(module.body):
        symbols = ir.SymbolTable(module.operation)
        worker_name = "replica_worker"
        while worker_name in symbols:
            worker_name += "_"
        ir.SymbolTable.replace_all_symbol_uses("main", worker_name, module.operation)
        ir.SymbolTable.set_symbol_name(worker, worker_name)
        entry = func.FuncOp("main", (inputs, outputs))
        block = entry.add_entry_block()
        with ir.InsertionPoint(block):
            program = ir.ArrayAttr.get([ir.FlatSymbolRefAttr.get(worker_name)])
            parallel = ir.Operation.create(
                "interpreter.run_parallel",
                operands=list(block.arguments) * replicas,
                results=outputs * replicas,
                attributes={"programs": ir.ArrayAttr.get([program] * replicas)},
            )
            func.ReturnOp(list(parallel.results)[: len(outputs)])


def evaluate(source: Path, inputs: list[np.ndarray]) -> list[np.ndarray]:
    with ir.Context() as context:
        stablehlo.register_dialect(context)
        stablehlo.register_interpreter_dialect(context)
        # Fallbacks might be used in case the interpreter is not able to interpret the usual test but
        # there exists equivalent code that can be used to compute the reference. e.g a decomposed version.
        fallback = source.with_name("stablehlo_interpreter_fallback.mlir")
        if fallback.is_file():
            source = fallback
        module = ir.Module.parse(source.read_text())
        module.operation.verify()
        main = ir.SymbolTable(module.operation)["main"]
        arguments = main.regions[0].blocks[0].arguments
        attributes = []
        for value, argument in zip(inputs, arguments, strict=True):
            element_type = ir.RankedTensorType(argument.type).element_type
            signless = (
                not isinstance(element_type, ir.IntegerType) or element_type.is_signless
            )
            attributes.append(ir.DenseElementsAttr.get(value, signless=signless))
        if "mhlo.num_replicas" in module.operation.attributes:
            replicas = ir.IntegerAttr(module.operation.attributes["mhlo.num_replicas"])
            wrap_replicas(module, main, replicas.value)
            module.operation.verify()
        results = stablehlo.eval_module(module, attributes)
        return [np.array(result) for result in results]
