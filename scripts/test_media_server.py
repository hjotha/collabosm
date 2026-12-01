"""Verify media options through HTTP with simulated generation."""
from contextlib import closing, contextmanager, nullcontext
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from media_server import Handler, Media, generator


@contextmanager
def serve(profile, generate):
    with tempfile.TemporaryDirectory() as output, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.media = Media(profile, profile, "recipe", {}, generate, output)
        server.authorization = b"Bearer test"
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()
        try:
            yield server.server_address
        finally:
            server.shutdown()
            worker.join()


def request(address, route, body=None):
    with closing(HTTPConnection(*address, timeout=2)) as conn:
        method = "POST" if body is not None else "GET"
        conn.request(method, route, json.dumps(body) if body is not None else None,
                     {"Authorization": "Bearer test", "Content-Type": "application/json"})
        response = conn.getresponse()
        return response.status, json.loads(response.read())


class MediaSettings(unittest.TestCase):
    def test_image_uses_selected_size_and_preserves_default(self):
        generate = Mock(return_value=b"PNG")
        route = "/v1/images/generations"
        body = {"prompt": "A red boat", "seed": 42}
        with serve("z-image", generate) as address:
            auth_status, status = request(address, "/v1/status")
            self.assertEqual(auth_status, 200)
            self.assertIn("576x1024", status["media"]["settings"]["size"])
            for size, dimensions in [(None, (1024, 1024)), ("576x1024", (576, 1024))]:
                payload = dict(body, size=size) if size else body
                self.assertEqual(request(address, route, payload)[0], 200)
                generate.assert_called_with("A red boat", 42, None, None, *dimensions, 1)
            self.assertEqual(request(address, route, dict(body, size="4096x4096"))[0], 400)
            self.assertEqual(request(address, route, dict(body, seconds=1))[0], 400)
            self.assertEqual(generate.call_count, 2)

    def test_video_uses_advertised_size_and_duration(self):
        export = Mock(side_effect=lambda _frames, path, fps: Path(path).write_bytes(b"MP4"))
        pipeline = Mock(return_value=SimpleNamespace(frames=[[]]))
        dependencies = {
            "torch": SimpleNamespace(Generator=lambda: SimpleNamespace(manual_seed=int), inference_mode=nullcontext),
            "diffusers.utils": SimpleNamespace(export_to_video=export),
        }
        with patch.dict("sys.modules", dependencies), patch("media_server.load_pipeline", return_value=pipeline):
            generate = generator("wan21", Path())
        route = "/v1/videos"
        body = {"prompt": "A red boat", "seed": 42}
        with serve("wan21", generate) as address:
            _, status = request(address, "/v1/status")
            settings = status["media"]["settings"]
            self.assertEqual(settings["seconds"], ["1"])
            self.assertIn("272x480", settings["size"])
            for seconds in ("1", True, 3):
                self.assertEqual(request(address, route, dict(body, seconds=seconds))[0], 400)
            scenarios = [(dict(body, size="480x288"), (480, 288, 33)),
                         (dict(body, size="272x480", seconds=1), (272, 480, 17))]
            for payload, params in scenarios:
                status_code, job = request(address, route, payload)
                self.assertEqual(status_code, 202)
                deadline = time.monotonic() + 2
                while job["status"] == "in_progress" and time.monotonic() < deadline:
                    _, job = request(address, f'{route}/{job["id"]}')
                self.assertEqual(job["status"], "completed")
                options = pipeline.call_args.kwargs
                self.assertEqual((options["width"], options["height"], options["num_frames"]), params)
                self.assertEqual(export.call_args.kwargs["fps"], 16)


if __name__ == "__main__":
    unittest.main()
