"""Export a trained model on Windows, where tf2onnx cannot reopen an open temp file."""

from __future__ import annotations

import argparse
import importlib
import os
import tempfile
from pathlib import Path

export_module = importlib.import_module("fast_plate_ocr.cli.export")


class ClosedTempPath:
    """Named temporary path whose handle is closed before tf2onnx writes to it."""

    def __init__(self, suffix: str) -> None:
        fd, self.name = tempfile.mkstemp(suffix=suffix)
        os.close(fd)

    def __enter__(self) -> ClosedTempPath:
        return self

    def __exit__(self, *_: object) -> None:
        Path(self.name).unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--plate-config-file", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--simplify", action="store_true")
    args = parser.parse_args()

    export_module.NamedTemporaryFile = ClosedTempPath
    cli_args = [
        "--model", str(args.model),
        "--format", "onnx",
        "--plate-config-file", str(args.plate_config_file),
        "--save-dir", str(args.save_dir),
    ]
    if not args.simplify:
        cli_args.append("--no-simplify")
    export_module.export.main(args=cli_args, standalone_mode=False)


if __name__ == "__main__":
    main()
