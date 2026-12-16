"""Launch BeeLlama with a numbered URL pair for Qwen4's separately named n-gram.

BeeLlama expands --model-url into two numbered URLs. It resolves redirects
before fetching ranges, so the model bytes go directly from the CDN to its
loader. Keep the two redirects available for retries until the server exits.
"""
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


def main(argv):
    first = os.environ["LLAMA_FILE"]
    second = first.removesuffix("-00001-of-00002.gguf") + "-00002-of-00002.gguf"
    base = f'https://huggingface.co/{os.environ["MODEL_REPO"]}/resolve/{os.environ["MODEL_REVISION"]}/'
    urls = {"/" + first: base + first, "/" + second: base + os.environ["LLAMA_SHARD"]}

    class Redirect(BaseHTTPRequestHandler):
        def do_HEAD(self):
            if self.path not in urls:
                self.send_error(404)
                return
            self.send_response(307)
            self.send_header("Location", urls[self.path])
            self.end_headers()

        do_GET = do_HEAD

    with HTTPServer(("127.0.0.1", 0), Redirect) as server:
        url = f"http://127.0.0.1:{server.server_port}/{first}"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return subprocess.call([*argv, "--model-url", url])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
