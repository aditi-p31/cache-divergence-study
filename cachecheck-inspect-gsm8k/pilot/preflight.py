"""Two unrelated requests to check telemetry before any study examples run."""
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import match
from inspect_ai.solver import generate, system_message


@task
def cache_preflight():
    prefix = ("This is a test of request bookkeeping. Return only the requested digit.\n"
              + "The following neutral words are filler for a shared prefix. " * 20)
    return Task(
        dataset=MemoryDataset([Sample(id=i, input=f"Return {i}.", target=str(i)) for i in (3, 7)]),
        solver=[system_message(prefix), generate()],
        scorer=match(numeric=True),
    )
