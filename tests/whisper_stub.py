#!/usr/bin/env python3
"""Controlled private worker for lifecycle tests; does not perform inference."""
import argparse
import http.server
import json
from pathlib import Path
import time

parser = argparse.ArgumentParser()
parser.add_argument("--host")
parser.add_argument("--model")
parser.add_argument("--port", type=int)
parser.add_argument("--request-path")
parser.add_argument("--language")
parser.add_argument("--suppress-nst", action="store_true")
parser.add_argument("--threads")
parser.add_argument("--public")
args = parser.parse_args()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        Path("request.bin").write_bytes(body)
        if Path(args.model).name == "hang.bin":
            time.sleep(60)
        self.send_response(200)
        self.end_headers()
        # Match whisper.cpp's segment boundaries and leading segment whitespace.
        self.wfile.write(json.dumps({"text": " \tA reusable \r\n \n  speech module.\n"}).encode())


with http.server.HTTPServer((args.host, args.port), Handler) as server:
    server.serve_forever()
