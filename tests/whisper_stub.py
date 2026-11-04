#!/usr/bin/env python3
"""Controlled private worker for lifecycle tests; does not perform inference."""
import argparse
import http.server
from pathlib import Path
import socketserver
import time

parser = argparse.ArgumentParser()
parser.add_argument("--host")
parser.add_argument("--model")
args, _ = parser.parse_known_args()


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
        self.wfile.write(b'{"text":"A reusable speech module."}')


with socketserver.UnixStreamServer(args.host, Handler) as server:
    server.serve_forever()
