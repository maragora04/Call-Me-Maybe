"""Pydantic models for the input and output files."""

from pydantic import BaseModel


class ParameterDef(BaseModel):
    """Type information for one function parameter."""

    type: str


class ReturnDef(BaseModel):
    """Type information for a function's return value."""

    type: str


class FunctionDef(BaseModel):
    """One entry of functions_definition.json."""

    name: str
    description: str
    parameters: dict[str, ParameterDef]
    returns: ReturnDef


class PromptItem(BaseModel):
    """One entry of function_calling_tests.json."""

    prompt: str


class FunctionCall(BaseModel):
    """One entry of the output file function_calls.json."""

    prompt: str
    name: str
    parameters: dict[str, float | int | str | bool]
