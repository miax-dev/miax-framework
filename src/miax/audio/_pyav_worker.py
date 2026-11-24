"""Audio preparation inside an explicitly configured PyAV worker."""

from fractions import Fraction
import importlib
import io
import sys


class _TooLong(Exception):
    pass


def prepare_audio(media_format: str, denoise: bool, max_bytes: int, max_seconds: int) -> int:
    av = importlib.import_module("av")
    data = sys.stdin.buffer.read(max_bytes + 1)
    if not data or len(data) > max_bytes:
        return 3
    if denoise and "afftdn" not in av.filter.filters_available:
        print("The selected audio runtime does not provide the afftdn filter.", file=sys.stderr)
        return 5

    output = bytearray()
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    graph = source = sink = None

    def append(frame) -> None:
        for converted in resampler.resample(frame):
            output.extend(bytes(converted.planes[0])[:converted.samples * 2])
            if len(output) > max_seconds * 32000:
                raise _TooLong

    def drain_filter() -> None:
        while True:
            try:
                append(sink.pull())
            except (av.error.BlockingIOError, av.error.EOFError):
                return

    try:
        with av.open(io.BytesIO(data), mode="r", format=media_format) as container:
            stream = next((item for item in container.streams if item.type == "audio"), None)
            if stream is None:
                return 3
            for frame in container.decode(stream):
                if not denoise:
                    append(frame)
                    continue
                if graph is None:
                    graph = av.filter.Graph()
                    source = graph.add_abuffer(
                        sample_rate=frame.sample_rate, format=frame.format.name,
                        layout=frame.layout.name,
                        time_base=frame.time_base or Fraction(1, frame.sample_rate),
                    )
                    effect = graph.add("afftdn", "nr=6:tn=1:gs=5")
                    sink = graph.add("abuffersink")
                    source.link_to(effect)
                    effect.link_to(sink)
                    graph.configure()
                source.push(frame)
                drain_filter()
            if source is not None:
                source.push(None)
                drain_filter()
            append(None)
    except _TooLong:
        return 4
    except (av.error.FFmpegError, EOFError, OSError, ValueError) as error:
        print(f"Audio decoding failed: {type(error).__name__}", file=sys.stderr)
        return 3
    if not output:
        return 3
    sys.stdout.buffer.write(output)
    return 0
