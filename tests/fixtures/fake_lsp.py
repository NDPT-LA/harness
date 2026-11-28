"""A minimal LSP server: reports an error on every line containing 'usr'."""

import json
import sys


def read():
    headers = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            sys.exit(0)
        line = line.decode().strip()
        if not line:
            break
        k, _, v = line.partition(":")
        headers[k.lower()] = v.strip()
    return json.loads(sys.stdin.buffer.read(int(headers["content-length"])))


def send(msg):
    body = json.dumps(msg).encode()
    sys.stdout.buffer.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    sys.stdout.buffer.flush()


def publish(uri, text):
    diags = [{"range": {"start": {"line": i, "character": line.index("usr")}, "end": {"line": i, "character": 0}},
              "severity": 1, "message": '"usr" is not defined', "source": "fakecheck"}
             for i, line in enumerate(text.splitlines()) if "usr" in line]
    send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": uri, "diagnostics": diags}})


while True:
    msg = read()
    m = msg.get("method")
    if m == "initialize":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {"textDocumentSync": 1}}})
    elif m == "shutdown":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
    elif m == "exit":
        sys.exit(0)
    elif m == "textDocument/didOpen":
        d = msg["params"]["textDocument"]
        publish(d["uri"], d["text"])
    elif m == "textDocument/didChange":
        publish(msg["params"]["textDocument"]["uri"], msg["params"]["contentChanges"][-1]["text"])
