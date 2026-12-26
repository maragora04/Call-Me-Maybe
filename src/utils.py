import json
import sys
from pathlib import Path
from pydantic import TypeAdapter, ValidationError
from .models import FunctionDef


def load_functions(path: str) -> list[FunctionDef]:
    """Load and validate the function definitions file."""
    try:
        with Path(path).open() as f:
            raw = json.load(f)
        return TypeAdapter(list[FunctionDef]).validate_python(raw)
    except FileNotFoundError:
        print(f"Error: file not found: {path}")
        sys.exit[1]
    except json.JSONDecodeError as e:
        print(f"Error: invalid JSON in {path}: {e}")
        sys.exit[1]
    except ValidationError as e:
        print(f"Error: bad format in {path}:\n{e}")
        sys.exit[1]

# data = [call.model_dump() for call in results]
# json.dump(data, f, indent=2)