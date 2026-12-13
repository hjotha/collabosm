"""Verify the TPU launch and the defaults applied by the local API, without a TPU."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

import recipe

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "frontend"))
from collabosm import apply_sampling
from control import Control

RID = "tpu-v6e-1/qwen38-27b-mashbox"


class MashboxRecipeTest(unittest.TestCase):
    def setUp(self):
        self.recipe = next(r for r in recipe.flat(recipe.load()) if r["id"] == RID)

    def test_launch(self):
        env = self.recipe["env"]
        self.assertEqual(env["MASHBOX_CONTEXT"], env["CACHE_SIZE"])
        self.assertEqual(int(env["CACHE_SIZE"]), 90112)
        self.assertEqual(self.recipe["facts"]["context"]["v"], 90112)
        self.assertEqual(self.recipe["cu_per_hour"], 7.1)
        self.assertTrue(self.recipe["facts"]["cu_per_hour"]["measured"])
        self.assertEqual(env["MTP"], "1")
        self.assertEqual(env["NDT"], "3")
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / "bin/mashbox"
            exe.parent.mkdir()
            exe.write_text("#!/bin/sh\nprintf '%s\\n' \"$JAX_PLATFORMS\" \"$MASHBOX_KV_CACHE\" \"$@\"\n")
            exe.chmod(0o755)
            for enabled, expected in (("1", "3"), ("0", "0")):
                cmd = 'source "$1"; MASHBOX_VENV="$PWD"; mashbox_start; wait "$!"'
                subprocess.run(["bash", "-eu", "-c", cmd, "_", ROOT / "scripts/mashbox.sh"],
                               cwd=work, check=True, timeout=5,
                               env={**os.environ, **env, "PORT": "8090", "KEY_FILE": "key",
                                    "LOG": "log", "MTP": enabled})
                args = (Path(work) / "log").read_text().splitlines()
                self.assertEqual(args[:4], ["tpu", "int8", "run", "qwen3-8-27b"])
                flags = dict(zip(args[4::2], args[5::2]))
                self.assertEqual(flags["--ctx"], env["CACHE_SIZE"])
                self.assertEqual(flags["--slots"], "1")
                self.assertEqual(flags["--mtp"], expected)
                self.assertEqual(flags["--cache-ram"], "0")

    def test_profiles(self):
        ctl = Control.__new__(Control)
        ctl.lock = threading.Lock()
        ctl.state = dict(stage="ready", selected=RID, live_model="qwen3-8-27b")
        model, profiles = ctl.generation_settings()
        self.assertEqual(model, "qwen3-8-27b")
        self.assertEqual(profiles, self.recipe["sampling"])
        for path, data, thinking in [
                ("/v1/chat/completions", {}, False),
                ("/v1/chat/completions", {"enable_thinking": True}, True),
                ("/v1/chat/completions", {"enable_thinking": True,
                                          "chat_template_kwargs": {"enable_thinking": False}}, False),
                ("/v1/responses", {"reasoning": {"effort": "high"}}, True),
                ("/v1/responses", {"reasoning": {"effort": "minimal"}}, False),
                ("/v1/messages", {"thinking": {"type": "adaptive"}}, True)]:
            apply_sampling(data, path, profiles)
            self.assertEqual((data["temperature"], data["top_p"], data["presence_penalty"]),
                             (1.0, 0.95, 0) if thinking else (0.7, 0.8, 1.5))
            self.assertEqual((data["top_k"], data["min_p"], data["repetition_penalty"]), (20, 0, 1))
        custom = dict(temperature=0, top_p=0.99, top_k=0, presence_penalty=0, stream=True)
        result = custom.copy()
        apply_sampling(result, "/v1/chat/completions", profiles)
        self.assertEqual(custom, {k: result[k] for k in custom})
        ctl.state["stage"] = "stopped"
        self.assertEqual(ctl.generation_settings(), (None, None))
        ctl.state.update(stage="ready", selected="l4/swift-qwen38-iq3s")
        self.assertIsNone(ctl.generation_settings()[1])
