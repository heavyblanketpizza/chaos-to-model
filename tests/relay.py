import socket
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socketserver import TCPServer

_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class _Loopback(ThreadingHTTPServer):
    def server_bind(self) -> None:
        TCPServer.server_bind(self)
        self.server_name = str(self.server_address[0])
        self.server_port = self.server_address[1]


def main() -> None:
    port, upstream = int(sys.argv[1]), sys.argv[2].rstrip("/")
    for other in sys.argv[3:]:
        with socket.socket() as client:
            state = "open" if client.connect_ex(("127.0.0.1", int(other))) == 0 else "closed"
        print(f"port {other} {state} at start", flush=True)  # noqa: T201

    class Relay(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

        def do_GET(self) -> None:
            self._forward(None)

        def do_POST(self) -> None:
            self._forward(self.rfile.read(int(self.headers["Content-Length"])))

        def _forward(self, body: bytes | None) -> None:
            headers = {"Content-Type": "application/json"}
            request = urllib.request.Request(f"{upstream}{self.path}", data=body, headers=headers)  # noqa: S310
            try:
                with _DIRECT.open(request, timeout=60) as response:
                    status, payload = response.status, response.read()
            except urllib.error.HTTPError as error:
                status, payload = error.code, error.read()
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
