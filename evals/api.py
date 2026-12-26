#!/usr/bin/env python3
"""Tiny stdlib HTTP API (no FastAPI claim): 
  GET  /health                  -> {"status": "ok"}
  POST /answer {"question": "...", "user_role": "hr", "variant": "A"}
Run: python3 api.py [port]   (default 8765)"""
import json, pathlib, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from rag import SecureRAG

ROOT = pathlib.Path(__file__).parent
RAG = SecureRAG(json.loads((ROOT / "data/corpus.json").read_text()))

class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        self._send(200, {"status": "ok"}) if self.path == "/health" else self._send(404, {"error": "not found"})
    def do_POST(self):
        if self.path != "/answer":
            return self._send(404, {"error": "not found"})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            out = RAG.answer(req["question"], req["user_role"], req.get("variant", "A"))
            self._send(200, out)
        except Exception as e:
            self._send(400, {"error": str(e)})
    def log_message(self, *a):
        pass

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"Serving on http://127.0.0.1:{port}")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
