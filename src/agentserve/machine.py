"""What a timing was measured on. Every speed number is stored next to this."""

import os
import platform
from typing import Any


def describe() -> dict[str, Any]:
    import torch

    one, five, fifteen = os.getloadavg()
    return {
        "machine": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "load_average": [round(one, 1), round(five, 1), round(fifteen, 1)],
        "shared_machine": True,
    }
