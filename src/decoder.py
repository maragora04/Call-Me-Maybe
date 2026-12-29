from llm_sdk import Small_LLM_Model
import numpy
from pydantic import BaseModel, ConfigDict
from .models import FunctionCall, FunctionDef

NUM_CHARS = set("0123456789-.")


def is_valid_number_prefix(sign: str) -> bool:
    """True if sign could still grow into a valid number."""
    if not set(sign) <= NUM_CHARS:
        return False
    if sign.count("-") >= 1 or sign.count(".") >= 1:
        return False
    return "-" not in sign or sign.startswith("-")


class ConstrainedDecoder(BaseModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)
    llm: Small_LLM_Model
    id_to_str: dict[int, str]

    def _pick_best_token(self, input_ids: list[int],
                         allowed: list[int]) -> int:
        if not allowed:
            raise ValueError("Not a valid token")
        score = numpy.array(self.llm.get_logits_from_input_ids(input_ids))
        mask = numpy.full_like(score, -numpy.inf)
        mask[allowed] = score[allowed]
        return (int(numpy.argmax(mask)))

    def _encode(self, text: str) -> list[int]:
        ids: list[int] = self.llm.encode(text)[0].tolist()
        return ids

    def choose_name(self, input_ids: list[int], names: list[str]) -> str:
        generated = ""
        end_ids = [t for t, s in self.id_to_str.items()
                   if s.startswith("\n")]
        while True:
            allowed = [
                t for t, s in self.id_to_str.items()
                if s and any(n.startswith(generated + s) for n in names)
            ]
            if generated in names:
                allowed += end_ids
            tid = self._pick_best_token(input_ids, allowed)
            if self.id_to_str[tid].startswith("\n"):
                return generated
            input_ids.append(tid)
            generated += self.id_to_str[tid]
            if generated in names and not any(
                n != generated and n.startswith(generated) for n in names
            ):
                return generated

    def generate_number(self, input_ids: list[int], end: str,
                        integer: bool = False) -> float:
        """Generate a number; `end` is the char that follows it."""
        generated = ""
        for _ in range(40):  # safety limit
            allowed = [
                t for t, s in self.id_to_str.items()
                if s and is_valid_number_prefix(generated + s)
                and not (integer and "." not in s)
            ]
            # the number may only end right after a digit
            if generated and generated[-1].isdigit():
                allowed += [
                    t for t, s in self.id_to_str.items()
                    if s.startswith(end)
                ]
            tid = self._pick_best_token(input_ids, allowed)
            if self.id_to_str[tid].startswith(end):
                return float(generated)
            input_ids.append(tid)
            generated += self.id_to_str[tid]
        raise ValueError("Number is too long, maybe try a shorter number?")

    def generate_string(self, input_ids: list[int], end: str) -> str:
        input_ids = self._encode('"')
        allowed = [
            t for t, s in self.id_to_str.items()
            if s and s.isascii() and s.isprintable() and '"' not in s[-1:]
        ]
        generated = ""
        for _ in range(100):
            tid = self._pick_best_token(input_ids, allowed)
            text = self.id_to_str[tid]
            if text.startswith('"'):
                input_ids += self.encode('"')
                return generated
            input_ids.append(tid)
            generated += text
        raise ValueError("String is too long, maybe try a shorter string?")

    def generate_boolean(self, input_ids: list[int], end: str) -> bool:
        "Let the model choose between True and False, according to the prompt"
        return self.choose_name(input_ids, ["true", "false"]) == "true"

    def decode(self, prompt: str,
               functions: list[FunctionDef]) -> FunctionCall:
        names = [f.name for f in functions]
        listing = "\n".join(f"{f.name}: {f.description}"
                            for f in functions)
        text = (f"Functions:\n{listing}\n\n"
                f"Request: {prompt}\nFunction to call:\n")
        input_ids = self._encode(text)
        name = self.choose_name(input_ids, names)
        func = next(f for f in functions if f.name == name)
        input_ids += self._encode("\nArguments: {")
        params: dict[str, float | int | str | bool] = {}
        items = list(func.parameters.items())

        for i, (param_name, param_def), in enumerate(items):
            if i == len(items) - 1:
                end = "}"
            else:
                end = ","
            lead = "" if i == 0 else ", "
            input_ids += self._encode(f'{lead}"{param_name}": ')
            if param_def.type == "number":
                params[param_name] = self.generate_number(input_ids, end)
            elif param_def.type == "string":
                params[param_name] = self.generate_string(input_ids, end)
            elif param_def.type == "boolean":
                params[param_name] = self.generate_boolean(input_ids, end)
            elif param_def.type == "integer":
                params[param_name] = self.generate_number(input_ids,
                                                          end, integer=True)
            else:
                raise NotImplementedError(f"type {param_def.type} "
                                          "not implemented yet, "
                                          "maybe try an implemented one?")
        return FunctionCall(prompt=prompt, name=name, parameters=params)
