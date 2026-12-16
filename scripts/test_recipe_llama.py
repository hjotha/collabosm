"""Verify the recipe preview against the generated INI and llama-server arguments offline."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import provision
import recipe

BASH = shutil.which("bash")


@unittest.skipUnless(BASH and Path(BASH).parent.name.lower() != "windowsapps", "needs Bash")
class LlamaRecipeTests(unittest.TestCase):
    def test_qwen4_l4_context_and_panel(self):
        row = next(r for r in recipe.flat(recipe.load()) if r["id"] == "l4/qwen4-35b-iq3xxs")
        self.assertTrue(row["runnable"])
        self.assertEqual(row["served_id"], "qwen4-35b-a3b-iq3xxs")
        self.assertEqual(row["facts"]["context"]["v"], 393216)
        self.assertFalse(row["facts"]["context"]["measured"])
        self.assertEqual(row["facts"]["vram_mib"]["v"], 21490)
        self.assertFalse(row["facts"]["vram_mib"]["measured"])
        self.assertEqual(row["facts"]["prefill_tps"]["v"], 1408.92)
        self.assertEqual(row["facts"]["decode_tps"]["v"], 79.19)
        self.assertEqual(row["eta_min"], 15)
        env = row["env"]
        self.assertNotIn("LLAMA_UPSTREAM_TAG", env)
        for key, value in {
            "ACCELERATOR": "L4", "SHAPE": "st", "NO_TUNNEL": "0",
            "BEELLAMA_ZIP": "beellama-l4-qwen4-c071c1429.zip", "LLAMA_CONTEXT": "393216",
            "LLAMA_KV_TYPE": "q8_0", "LLAMA_SPEC_KV_TYPE": "q8_0",
            "LLAMA_BATCH": "2048", "LLAMA_UBATCH": "512", "LLAMA_STREAM_VRAM": "1",
            "LLAMA_HF_THREADS": "16", "LLAMA_HF_CHUNK_MB": "8", "LLAMA_HF_DISK_MODE": "background",
            "TIER_S_CTX": "0", "TIER_M_CTX": "0", "LLAMA_MTP_DRAFT": "2",
            "LLAMA_MTP_DRAFT_L": "2", "LLAMA_MTP_P_MIN": "0.0",
            "LLAMA_REASONING_EFFORT": "xhigh",
        }.items():
            self.assertEqual(env[key], value, key)
        self.assertEqual(env["LLAMA_SHARD"], env["LLAMA_EXTRA_FILES"])
        self.assertEqual(env["MODEL_ID"], row["served_id"])

    def test_qwen4_split_stream_and_cache(self):
        env = recipe.launch_env(recipe.load(), "l4/qwen4-35b-iq3xxs")
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name in provision.KIT:
                if name.startswith("llama"):
                    src = (HERE / name).read_text(encoding="utf-8")
                    (root / name).write_text(src.replace("/content/collabosm-llama", "vm"), encoding="utf-8")
            server = root / "vm/llama/llama-server"
            server.parent.mkdir(parents=True)
            # Inspect the redirects locally without following them to Hugging Face.
            server.write_text("""#!/usr/bin/env python3
import http.client, json, sys, urllib.parse
args = sys.argv[1:]
routes = []
if "--model-url" in args:
    url = urllib.parse.urlsplit(args[args.index("--model-url") + 1])
    assert url.hostname == "127.0.0.1"
    for method, path in [("HEAD", url.path), ("GET", url.path.replace("-00001-", "-00002-")), ("GET", "/unknown")]:
        conn = http.client.HTTPConnection(url.hostname, url.port, timeout=2)
        conn.request(method, path)
        response = conn.getresponse()
        routes.append([response.status, response.getheader("Location")])
        conn.close()
with open("launch.json", "w") as out:
    json.dump([args, routes], out)
""", encoding="utf-8")
            server.chmod(0o755)
            env = dict(os.environ, **env)
            env.update(MODEL_DIR=str(root / "model"), PORT="8090", KEY_FILE="key", LOG="log")
            start = [BASH, "-euc", 'source ./llama.sh; llama_start; wait "$!"']
            install = [BASH, "-euc", 'source ./llama.sh; status() { :; }; ldd() { :; }; llama_install']
            result = subprocess.run(install, cwd=root, env=env, check=True, capture_output=True, timeout=5)
            self.assertIn(b"skipping pre-download", result.stdout)
            model = Path(env["MODEL_DIR"]) / env["LLAMA_FILE"]
            second = model.with_name(model.name.replace("-00001-", "-00002-"))
            self.assertFalse(model.exists())
            self.assertFalse(second.exists())
            subprocess.run(start, cwd=root, env=env, check=True, timeout=5)
            args, routes = json.loads((root / "launch.json").read_text())
            base = f'https://huggingface.co/{env["MODEL_REPO"]}/resolve/{env["MODEL_REVISION"]}/'
            self.assertEqual(routes, [[307, base + model.name], [307, base + env["LLAMA_SHARD"]], [404, None]])
            self.assertIn("--hf-stream-vram", args)
            self.assertNotIn("--shard", args)
            profile = {
                "--model": str(model), "--device": "CUDA0", "--ctx-size": "393216",
                "--batch-size": "2048", "--ubatch-size": "512", "--flash-attn": "on",
                "--cache-type-k": "q8_0", "--cache-type-v": "q8_0",
                "--spec-type": "draft-mtp", "--spec-draft-n-max": "2",
                "--spec-draft-type-k": "q8_0", "--spec-draft-type-v": "q8_0",
                "--reasoning-effort": "xhigh",
            }
            stream = {"--hf-download-threads": "16", "--hf-stream-chunk-mb": "8",
                      "--hf-stream-disk-mode": "background"}
            for option, value in (profile | stream).items():
                self.assertEqual(args[args.index(option) + 1], value, option)
            model.touch()
            self.assertNotEqual(subprocess.run(start, cwd=root, env=dict(env, LLAMA_STREAM_VRAM="0"),
                                               timeout=5).returncode, 0)
            second.touch()
            subprocess.run(start, cwd=root, env=env, check=True, timeout=5)
            args, routes = json.loads((root / "launch.json").read_text())
            self.assertEqual(routes, [])
            self.assertNotIn("--hf-stream-vram", args)
            for option, value in profile.items():
                self.assertEqual(args[args.index(option) + 1], value, option)
            self.assertFalse(second.is_symlink())

    def test_qwen4_local_build_checked_before_allocation(self):
        env = recipe.launch_env(recipe.load(), "l4/qwen4-35b-iq3xxs")
        self.assertRegex(env["BEELLAMA_ZIP_SHA256"], r"^[a-f0-9]{64}$")
        with tempfile.TemporaryDirectory() as work, patch.object(provision, "HERE", work + "/scripts"), \
                patch.dict(os.environ, {"HOME": work, "USERPROFILE": work}):
            archive = Path(work) / ".collabosm" / "bin" / env["BEELLAMA_ZIP"]
            archive.parent.mkdir(parents=True)
            archive.write_bytes(b"fixture")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                provision._beellama_zip(env)
            env["BEELLAMA_ZIP_SHA256"] = hashlib.sha256(b"fixture").hexdigest()
            self.assertEqual(Path(provision._beellama_zip(env)), archive)
            account_home = str(Path(work) / "account")
            with patch.dict(os.environ, {"HOME": account_home, "USERPROFILE": account_home}):
                with self.assertRaises(FileNotFoundError):
                    provision._beellama_zip(env)
                self.assertEqual(
                    Path(provision._beellama_zip(env, str(archive.parent.parent))), archive
                )
            archive.unlink()
            with self.assertRaises(FileNotFoundError):
                provision._beellama_zip(env)

    def test_gork_t4_uses_full_gguf_and_disables_mtp(self):
        env = recipe.launch_env(recipe.load(), "t4-free/gork-27b-iq3m")
        for key in ("LLAMA_CONTEXT", "TIER_S_CTX", "TIER_M_CTX"):
            self.assertEqual(env[key], "131072", key)
        for key in ("MTP", "LLAMA_MTP_DRAFT", "LLAMA_MTP_DRAFT_L", "LLAMA_STREAM_VRAM"):
            self.assertEqual(env[key], "0", key)
        self.assertEqual(env["LLAMA_SPEC_TYPE"], "none")

    def test_preview_matches_ini_and_launch_flags(self):
        reg = recipe.load()
        t4 = next(r for r in recipe.flat(reg) if r["id"] == "t4-free/swift-qwen38-iq3s")
        self.assertTrue(t4["high_mem"])
        self.assertEqual(t4["high_mem_ram_gb"], 50)
        # Distinct values catch a preset or CLI argument accidentally left hardcoded.
        recipe.find(reg, "g4/swift-qwen38-iq3s")["env"].update(
            LLAMA_BATCH=1024, LLAMA_UBATCH=128, LLAMA_MTP_DRAFT=3, LLAMA_MTP_DRAFT_L=1,
            LLAMA_MTP_P_MIN=0.75, LLAMA_KV_TYPE="q8_0", LLAMA_SPEC_KV_TYPE="f16",
        )
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name in provision.KIT:
                if name.startswith("llama"):
                    src = (HERE / name).read_text(encoding="utf-8")
                    (root / name).write_text(src.replace("/content/collabosm-llama", "vm"),
                                             encoding="utf-8", newline="\n")
            (root / "vm/llama").mkdir(parents=True)
            (root / "vm/llama/llama-server").touch()
            rows = recipe.flat(reg)
            # Keep coverage of the original upstream two-shard loader as well.
            qwen = next(r for r in rows if r["id"] == "l4/qwen4-35b-iq3xxs")
            upstream = dict(qwen["env"], LLAMA_UPSTREAM_TAG="b13171", LLAMA_KV_TYPE="q4_0",
                            LLAMA_SPEC_KV_TYPE="q4_0")
            rows.append(dict(qwen, id="upstream-control", env=upstream))
            for row in rows:
                env = row["env"]
                if env["ENGINE"] != "llama":
                    self.assertNotIn("LLAMA_BATCH", env)
                    continue
                run_env = dict(os.environ, **env)
                run_env.update(PORT="8090", KEY_FILE="key", LOG="log", LLAMA_STREAM_VRAM="1")
                if row["id"] == "t4-free/gork-27b-iq3m":
                    run_env["LLAMA_STREAM_VRAM"] = env["LLAMA_STREAM_VRAM"]
                    run_env["MODEL_DIR"] = str(root / "vm" / "gork-model")
                    model = Path(run_env["MODEL_DIR"]) / env["LLAMA_FILE"]
                    model.parent.mkdir(parents=True, exist_ok=True)
                    model.touch()
                if env.get("LLAMA_SHARD") and not env.get("LLAMA_UPSTREAM_TAG"):
                    run_env["MODEL_DIR"] = str(root / "vm" / "bee-model")
                    run_env["LLAMA_STREAM_VRAM"] = "0"
                    for name in (env["LLAMA_FILE"], env["LLAMA_SHARD"]):
                        path = Path(run_env["MODEL_DIR"]) / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.touch()
                if env.get("LLAMA_UPSTREAM_TAG"):
                    tag = env["LLAMA_UPSTREAM_TAG"]
                    runtime = root / "vm" / ("upstream-" + tag)
                    bindir = runtime / ("llama-" + tag)
                    cudart = runtime / f"cudart-llama-{tag}-bin-ubuntu-cuda-12.8-x64"
                    bindir.mkdir(parents=True)
                    cudart.mkdir()
                    (runtime / ".installed").touch()
                    (bindir / "llama-server").touch()
                    for lib in ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"):
                        (cudart / lib).touch()
                    run_env["MODEL_DIR"] = str(root / "vm" / "upstream-model")
                    run_env["LD_LIBRARY_PATH"] = "/inherited"
                    for name in (env["LLAMA_FILE"], env["LLAMA_SHARD"]):
                        path = Path(run_env["MODEL_DIR"]) / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.touch()
                mtp_path = None
                if env.get("LLAMA_MTP_URL"):
                    run_env["MODEL_DIR"] = env["MODEL_DIR"] = str(root / "vm/model")
                    mtp_path = Path(run_env["MODEL_DIR"]) / env["LLAMA_MTP_FILE"]
                    mtp_path.parent.mkdir(parents=True, exist_ok=True)
                    mtp_path.touch()
                with self.subTest(recipe=row["id"]):
                    subprocess.run([BASH, "-euc", '''
source ./llama.sh
nohup() { printf '%s\\n' "$@" > flags; printf '%s' "$LD_LIBRARY_PATH" > serve-path; }
llama_start
wait "$!"
'''], cwd=root, env=run_env,
                                   check=True, capture_output=True, text=True, timeout=5)
                    flags = (root / "flags").read_text().splitlines()
                    if env.get("LLAMA_UPSTREAM_TAG"):
                        self.assertEqual(flags[0], str((bindir / "llama-server").relative_to(root)))
                        paths = [str(d.relative_to(root)) for d in (bindir, cudart)]
                        paths += ["/usr/local/cuda/lib64", "/usr/lib64-nvidia", "/inherited"]
                        self.assertEqual((root / "serve-path").read_text().split(":"), paths)
                        # The bootstrap shell runs ldd independently of the serving shell.
                        install = [BASH, "-euo", "pipefail", "-c", """
source ./llama.sh
status() { :; }
ldd() { printf '%s' "$LD_LIBRARY_PATH" > install-path; }
llama_install
"""]
                        subprocess.run(install, cwd=root, env=run_env, check=True,
                                       capture_output=True, text=True, timeout=5)
                        self.assertEqual((root / "install-path").read_text().split(":"), paths)
                        (cudart / "libcublasLt.so.12").unlink()
                        failed = subprocess.run(install, cwd=root, env=run_env,
                                                capture_output=True, text=True, timeout=5)
                        self.assertNotEqual(failed.returncode, 0)
                        self.assertIn("libcublasLt.so.12", failed.stderr)
                        self.assertEqual(flags[flags.index("--shard") + 1],
                                         str(Path(run_env["MODEL_DIR"]) / env["LLAMA_SHARD"]))
                    elif env.get("LLAMA_SHARD"):
                        self.assertEqual(flags[0], "vm/llama/llama-server")
                        self.assertNotIn("--shard", flags)
                        self.assertIn("--reasoning-preserve", flags)
                        self.assertEqual(flags[flags.index("--kvarn-window-chunk") + 1], "4096")
                        model = Path(run_env["MODEL_DIR"]) / env["LLAMA_FILE"]
                        second = model.with_name(model.name.replace("-00001-", "-00002-"))
                        self.assertTrue(second.is_symlink())
                        self.assertTrue(second.samefile(model.parent / env["LLAMA_SHARD"]))
                    if env.get("LLAMA_SHARD") or env.get("LLAMA_UPSTREAM_TAG"):
                        for option, value in {
                            "--model": str(Path(run_env["MODEL_DIR"]) / env["LLAMA_FILE"]),
                            "--alias": env["MODEL_ID"],
                            "--device": "CUDA0",
                            "--ctx-size": env["LLAMA_CONTEXT"],
                            "--batch-size": env["LLAMA_BATCH"],
                            "--ubatch-size": env["LLAMA_UBATCH"],
                            "--spec-type": "draft-mtp",
                            "--spec-draft-n-max": env["LLAMA_MTP_DRAFT_L"],
                            "--spec-draft-p-min": env["LLAMA_MTP_P_MIN"],
                            "--spec-draft-type-k": env["LLAMA_SPEC_KV_TYPE"],
                            "--spec-draft-type-v": env["LLAMA_SPEC_KV_TYPE"],
                            "--reasoning-effort": "xhigh",
                            "--temp": "1", "--top-p": "0.95", "--top-k": "20",
                            "--min-p": "0.0", "--presence-penalty": "0.0", "--repeat-penalty": "1",
                            "--cache-type-k": env["LLAMA_KV_TYPE"],
                            "--cache-type-v": env["LLAMA_KV_TYPE"],
                        }.items():
                            self.assertEqual(flags[flags.index(option) + 1], value)
                        self.assertNotIn("--ctx-size-l", flags)
                        self.assertNotIn("--hf-stream-vram", flags)
                        continue
                    ini = (root / "vm/t4-production.ini").read_text().splitlines()
                    swift_or_gork = row["id"] in (t4["id"], "t4-free/gork-27b-iq3m")
                    effort = "xhigh" if swift_or_gork else "low"
                    self.assertEqual(env["LLAMA_REASONING_EFFORT"], effort)
                    self.assertEqual([line for line in ini if line.startswith("reasoning-effort = ")],
                                     [f"reasoning-effort = {effort}"] * 2)
                    self.assertEqual(flags[flags.index("--reasoning-effort") + 1], effort)
                    for tier, ctx, draft in (("s", "TIER_S_CTX", "LLAMA_MTP_DRAFT"),
                                              ("m", "TIER_M_CTX", "LLAMA_MTP_DRAFT"),
                                              ("l", "LLAMA_CONTEXT", "LLAMA_MTP_DRAFT_L")):
                        expected = {"ctx-size": ctx, "batch-size": "LLAMA_BATCH", "ubatch-size": "LLAMA_UBATCH",
                                    "spec-draft-n-max": draft, "cache-type-k": "LLAMA_KV_TYPE",
                                    "cache-type-v": "LLAMA_KV_TYPE"}
                        if tier != "l":
                            expected["spec-draft-p-min"] = "LLAMA_MTP_P_MIN"
                        for option, key in expected.items():
                            name = f"{option}-{tier}"
                            self.assertIn(f"{name} = {env[key]}", ini)
                            self.assertEqual(flags[flags.index("--" + name) + 1], env[key])
                    if row["id"] == "t4-free/gork-27b-iq3m":
                        self.assertNotIn("--hf-stream-vram", flags)
                        self.assertIn("spec-type = none", ini)
                        self.assertEqual(flags[flags.index("--spec-type") + 1], "none")
                        self.assertEqual(flags[flags.index("--gpu-layers") + 1], "62")
                    if row["id"] == t4["id"]:
                        self.assertIn("--hf-stream-vram", flags)
                        self.assertEqual(flags[flags.index("--spec-type") + 1], "draft-mtp")
                        self.assertEqual(flags[flags.index("--spec-draft-type-k") + 1], "kvarn4")
                        for option, value in (
                            ("--hf-download-threads", "16"),
                            ("--hf-stream-chunk-mb", "8"),
                            ("--hf-stream-disk-mode", "background"),
                        ):
                            self.assertEqual(flags[flags.index(option) + 1], value)
                    spec_kv = env.get("LLAMA_SPEC_KV_TYPE") or env["LLAMA_KV_TYPE"]
                    for suffix in ("k", "v"):
                        name = f"spec-draft-type-{suffix}"
                        self.assertIn(f"{name} = {spec_kv}", ini)
                        self.assertEqual(flags[flags.index("--" + name) + 1], spec_kv)
                        for tier in ("s", "m", "l"):
                            name = f"spec-draft-type-{suffix}-{tier}"
                            self.assertIn(f"{name} = {spec_kv}", ini)
                            self.assertEqual(flags[flags.index("--" + name) + 1], spec_kv)
                    for top_key in ("batch-size", "ubatch-size"):
                        val = str(env["LLAMA_BATCH" if top_key == "batch-size" else "LLAMA_UBATCH"])
                        self.assertIn(f"{top_key} = {val}", ini)
                        self.assertEqual(flags[flags.index("--" + top_key) + 1], val)
                    if str(env.get("LLAMA_EXL3_DIR", "0")) == "1":
                        self.assertIn(f"model = {env['MODEL_DIR']}", ini)
                        self.assertEqual(flags[flags.index("--model") + 1], env["MODEL_DIR"])
                        if str(env.get("LLAMA_STREAM_VRAM", "0")) == "1":
                            self.assertIn("--hf-stream-vram", flags)
                        else:
                            self.assertNotIn("--hf-stream-vram", flags)
                    else:
                        expected_model = f"{run_env['MODEL_DIR']}/{env['LLAMA_FILE']}"
                        self.assertIn(f"model = {expected_model}", ini)
                        self.assertEqual(flags[flags.index("--model") + 1], expected_model)
                    if mtp_path is not None:
                        self.assertEqual(flags[flags.index("--model-draft") + 1], str(mtp_path))
                        self.assertEqual(flags[flags.index("--spec-type") + 1], env["LLAMA_SPEC_TYPE"])
                        self.assertEqual(flags[flags.index("--spec-draft-n-max") + 1],
                                         str(env["LLAMA_MTP_DRAFT"]))

    def test_mtp_sidecar_recipe_is_pinned(self):
        reg = recipe.load()
        row = next(r for r in recipe.flat(reg) if r["id"] == "a100-40g/qwen38-fn-q20-mtp-beellama")
        self.assertEqual(row["status"], "experimental")
        env = row["env"]
        self.assertEqual(env["LLAMA_SPEC_TYPE"], "draft-mtp")
        self.assertEqual(env["LLAMA_MTP_DRAFT"], "2")
        self.assertEqual(env["LLAMA_MTP_DRAFT_L"], "2")
        self.assertEqual(env["LLAMA_SPEC_KV_TYPE"], "q8_0")
        self.assertRegex(env["LLAMA_MTP_SHA256"], r"^[0-9a-f]{64}$")
        self.assertRegex(env["LLAMA_MTP_URL"], r"/resolve/[0-9a-f]{40}/MTP/")
        self.assertNotIn("/resolve/main/", env["LLAMA_MTP_URL"])
        self.assertIn("collabosm-a100-parity5-20261121", env["BEELLAMA_ZIP_URL"])
        self.assertNotIn("parity2", env["BEELLAMA_ZIP_URL"])

    def test_exl3_dir_non_adaptive_flags(self):
        defaults = dict(
            line.rstrip().split("=", 1)
            for line in (HERE / "llama-defaults.env").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name in provision.KIT:
                if name.startswith("llama"):
                    src = (HERE / name).read_text(encoding="utf-8")
                    (root / name).write_text(src.replace("/content/collabosm-llama", "vm"),
                                             encoding="utf-8", newline="\n")
            (root / "vm/llama").mkdir(parents=True)
            (root / "vm/llama/llama-server").touch()
            (root / "vm/exl3").mkdir(parents=True)
            (root / "vm/exl3/config.json").write_text("{}", encoding="utf-8")
            run_env = dict(os.environ, **defaults)
            run_env.update(
                MODEL_REPO="turboderp/Qwen3.8-27B-exl3",
                MODEL_REVISION="516bf129059031c6da9416768ea6b7a1be00a8fc",
                MODEL_DIR="vm/exl3",
                MODEL_ID="qwen3.8-27b-exl3",
                LLAMA_EXL3_DIR="1",
                LLAMA_STREAM_VRAM="0",
                LLAMA_FILE="",
                LLAMA_CONTEXT="262144",
                TIER_S_CTX="0",
                TIER_M_CTX="0",
                LLAMA_BATCH="4096",
                LLAMA_UBATCH="2048",
                LLAMA_KV_TYPE="q4_0",
                LLAMA_SPEC_KV_TYPE="q8_0",
                LLAMA_MTP_DRAFT="4",
                LLAMA_MTP_DRAFT_L="4",
                LLAMA_MTP_P_MIN="0.65",
                PORT="8090",
                KEY_FILE="key",
                LOG="log",
            )
            subprocess.run([BASH, "-euc", """
source ./llama.sh
nohup() { printf '%s\n' "$@" > flags; }
llama_start
wait "$!"
"""], cwd=root, env=run_env, check=True, capture_output=True, text=True, timeout=5)
            ini = (root / "vm/t4-production.ini").read_text().splitlines()
            flags = (root / "flags").read_text().splitlines()
            self.assertIn("model = vm/exl3", ini)
            self.assertEqual(flags[flags.index("--model") + 1], "vm/exl3")
            self.assertNotIn("--hf-stream-vram", flags)
            self.assertEqual(flags[flags.index("--batch-size") + 1], "4096")
            self.assertEqual(flags[flags.index("--ubatch-size") + 1], "2048")
            self.assertEqual(flags[flags.index("--ctx-size-l") + 1], "262144")
            self.assertEqual(flags[flags.index("--spec-draft-n-max-m") + 1], "4")


if __name__ == "__main__":
    unittest.main()
