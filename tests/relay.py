import http.client
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socketserver import TCPServer
from urllib.parse import urlsplit


class _Loopback(ThreadingHTTPServer):
    def server_bind(self) -> None:
        TCPServer.server_bind(self)
        self.server_name = str(self.server_address[0])
        self.server_port = self.server_address[1]


def main() -> None:
    port, upstream = int(sys.argv[1]), sys.argv[2].rstrip("/")
    parsed = urlsplit(upstream)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"unsupported upstream URL: {upstream!r}")
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    upstream_host = parsed.hostname
    upstream_port = parsed.port
    upstream_prefix = parsed.path

    for other in sys.argv[3:]:
        with socket.socket() as client:
            state = "open" if client.connect_ex(("127.0.0.1", int(other))) == 0 else "closed"
        print(f"port {other} {state} at start", flush=True)  # noqa: T201

    class Relay(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

        def do_GET(self) -> None:
            self._forward("GET", None)

        def do_POST(self) -> None:
            self._forward("POST", self.rfile.read(int(self.headers["Content-Length"])))

        def _forward(self, method: str, body: bytes | None) -> None:
            headers = {"Content-Type": "application/json"}
            conn = conn_cls(upstream_host, upstream_port, timeout=60)
            try:
                conn.request(method, f"{upstream_prefix}{self.path}", body=body, headers=headers)
                response = conn.getresponse()
                status, payload = response.status, response.read()
            finally:
                conn.close()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = _Loopback(("127.0.0.1", port), Relay)
    print(f"relaying 127.0.0.1:{port} to {upstream}", flush=True)  # noqa: T201
    server.serve_forever()


if __name__ == "__main__":
    main()
