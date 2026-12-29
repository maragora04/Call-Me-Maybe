import argparse
from pydantic import BaseModel


DEFAULT_FUNCTIONS = "data/input/functions_definition.json"
DEFAULT_INPUT = "data/input/function_calling_tests.json"
DEFAULT_OUTPUT = "data/output/function_calls.json"


class ParseArgs(BaseModel):

    functions_definition: str = DEFAULT_FUNCTIONS
    input: str = DEFAULT_INPUT
    output: str = DEFAULT_OUTPUT

    @classmethod
    def parse_args(cls, argv: list[str] | None = None) -> "ParseArgs":
        parser = argparse.ArgumentParser(
            prog="python -m src",
            description="Translate human-language prompts "
            "into function calls.",
        )
        parser.add_argument(
            "--functions_definition",
            default=DEFAULT_FUNCTIONS,
            help=f"functions definition file (default: {DEFAULT_FUNCTIONS})",
        )
        parser.add_argument(
            "--input",
            default=DEFAULT_INPUT,
            help=f"input file (default: {DEFAULT_INPUT})",
        )
        parser.add_argument(
            "--output",
            default=DEFAULT_OUTPUT,
            help=f"output file (default: {DEFAULT_OUTPUT})",
        )
        namespace = parser.parse_args(argv)
        return cls(**vars(namespace))
