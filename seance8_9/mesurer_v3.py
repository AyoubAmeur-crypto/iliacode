"""Execute the original evaluator with the V3 chat client in this process."""
import runpy
from pathlib import Path

import client
from client_v3 import demander


if __name__ == "__main__":
    client.demander = demander
    runpy.run_path(str(Path(__file__).with_name("mesurer.py")), run_name="__main__")
