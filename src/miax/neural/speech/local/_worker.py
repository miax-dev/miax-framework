"""Entry point for optional speech providers in a separate process.

The host supplies an extracted provider environment and model paths. This is
process separation, not a security sandbox.
"""

import argparse
import importlib
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import struct
import sys

if getattr(sys, "frozen", False):
    standard_library = Path(sys._MEIPASS) / "stdlib.zip"
    if not standard_library.is_file():
        raise RuntimeError("The speech worker's standard library is missing.")
    sys.path.insert(0, str(standard_library))

if not __package__ and not getattr(sys, "frozen", False):
    # `python -I -S /path/to/_worker.py` also works with an installed framework.
    framework_root = str(Path(__file__).resolve().parents[4])
    sys.path.insert(0, framework_root)
    from miax.audio._pyav_worker import prepare_audio
    sys.path.pop(0)
else:
    from miax.audio._pyav_worker import prepare_audio


class _EnvironmentFinder(importlib.abc.MetaPathFinder):
    def __init__(self, site: Path, roots: set[str]):
        self.site = site
        self.roots = roots

    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] not in self.roots:
            return None
        if path is not None and any(not Path(item).resolve().is_relative_to(self.site) for item in path):
            raise ImportError("A provider dependency resolved outside the selected environment.")
        spec = importlib.machinery.PathFinder.find_spec(fullname, path if path is not None else [str(self.site)])
        if spec is None:
            raise ModuleNotFoundError(f"The selected provider environment does not contain {fullname}.")
        return spec


def _activate_environment(directory: str, required: str) -> None:
    site = Path(directory)
    if not site.is_absolute():
        raise ValueError("A provider environment must be an absolute path.")
    site = site.resolve(strict=True)
    if not site.is_dir():
        raise ValueError("The provider environment is not a directory.")
    roots = set()
    for item in site.iterdir():
        name = item.name.partition(".")[0]
        if name.isidentifier() and (item.is_dir() or item.suffix == ".py"
                or any(item.name.endswith(suffix) for suffix in importlib.machinery.EXTENSION_SUFFIXES)):
            roots.add(name)
    if required not in roots:
        raise ValueError("The selected provider is absent from its environment.")
    for name, module in tuple(sys.modules.items()):
        if name.partition(".")[0] not in roots or module is None:
            continue
        origin = getattr(module, "__file__", None)
        locations = getattr(module, "__path__", ())
        if ((origin and not Path(origin).resolve().is_relative_to(site))
                or any(not Path(item).resolve().is_relative_to(site) for item in locations)):
            raise ImportError(f"Provider dependency {name!r} was loaded from another environment.")
    sys.path.insert(0, str(site))
    sys.meta_path.insert(0, _EnvironmentFinder(site, roots))


def _read_exact(stream, size: int) -> bytes:
    result = bytearray()
    while len(result) < size:
        chunk = stream.read(size - len(result))
        if not chunk:
            raise EOFError("The speech request ended early.")
        result.extend(chunk)
    return bytes(result)


def _transcribe(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="speech worker transcribe")
    parser.add_argument("--model", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--max-seconds", type=int, required=True)
    args = parser.parse_args(arguments)
    if not 0 < args.max_seconds <= 3600 or not Path(args.model).is_absolute() or not Path(args.model).is_file():
        raise ValueError("The selected model or recording limit is invalid.")

    # Native providers can print on fd 1; keep protocol messages on its duplicate.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def send(value: dict) -> None:
        output.write(json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode("ascii") + b"\n")

    numpy = importlib.import_module("numpy")
    binding = importlib.import_module("pywhispercpp.model")
    if args.language not in binding.Model.available_languages():
        send({"type": "error", "code": "unsupported_language"})
        return 3
    model = binding.Model(
        args.model, context_params={"use_gpu": False}, language=args.language,
        no_context=True, suppress_nst=True, print_progress=False, print_realtime=False,
        temperature=0.0, temperature_inc=0.0,
    )
    if args.language != "en" and not binding.pw.whisper_is_multilingual(model._ctx):
        send({"type": "error", "code": "unsupported_language"})
        return 3
    send({"type": "ready"})
    while True:
        first = sys.stdin.buffer.read(1)
        if not first:
            return 0
        header = first + _read_exact(sys.stdin.buffer, 3)
        size = struct.unpack(">I", header)[0]
        if not size or size % 2 or size > args.max_seconds * 32000:
            raise ValueError("The speech request has invalid PCM data.")
        samples = numpy.frombuffer(_read_exact(sys.stdin.buffer, size), dtype="<i2").astype(numpy.float32) / 32768.0
        segments = model.transcribe(samples)
        text = " ".join(line.strip() for segment in segments for line in segment.text.splitlines() if line.strip())
        if len(text) > 16000:
            raise ValueError("The speech result exceeds its output limit.")
        send({"type": "result", "text": text})


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="speech worker")
    parser.add_argument("operation", choices=("transcribe", "synthesize", "audio"))
    parser.add_argument("--site", required=True)
    args, remaining = parser.parse_known_args(arguments)
    required = {"transcribe": "pywhispercpp", "synthesize": "piper", "audio": "av"}[args.operation]
    _activate_environment(args.site, required)
    if args.operation == "transcribe":
        return _transcribe(remaining)
    if args.operation == "synthesize":
        sys.stdin.reconfigure(encoding="utf-8")
        sys.argv = ["piper", *remaining]
        importlib.import_module("piper.__main__").main()
        return 0
    audio = argparse.ArgumentParser(prog="speech worker audio")
    audio.add_argument("--format", required=True, choices=("matroska", "ogg", "mov", "wav"))
    audio.add_argument("--denoise", action="store_true")
    audio.add_argument("--max-bytes", type=int, required=True)
    audio.add_argument("--max-seconds", type=int, required=True)
    options = audio.parse_args(remaining)
    if not 0 < options.max_bytes <= 64 * 1024 * 1024 or not 0 < options.max_seconds <= 3600:
        raise ValueError("The audio processing limits are invalid.")
    return prepare_audio(options.format, options.denoise, options.max_bytes, options.max_seconds)


if __name__ == "__main__":
    sys.exit(main())
