"""Check release helpers without API calls, model downloads, or GPU inference."""

import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("bash"), "Bash is required")
class ReleaseScriptTests(unittest.TestCase):
    def generation_run(self, fail=False):
        with tempfile.TemporaryDirectory(prefix="release scripts ") as directory:
            root = Path(directory)
            shutil.copy2(ROOT / "generate_prompt_and_generate_image.sh", root)
            config = root / "private config.json"
            config.write_text("{}")
            bin_dir = root / "bin"
            bin_dir.mkdir()
            executable = bin_dir / "python"
            executable.write_text(
                '#!/usr/bin/env bash\n'
                'printf "%s\\n" "$@" >> "$CALL_LOG"\n'
                'if [[ "${FAIL_PROMPT:-0}" == 1 && "$1" == prompt_generator.py ]]; then exit 9; fi\n'
            )
            executable.chmod(0o755)
            log = root / "calls.txt"
            env = {**os.environ, "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
                   "CALL_LOG": str(log), "FAIL_PROMPT": "1" if fail else "0"}
            result = subprocess.run(
                ["bash", str(root / "generate_prompt_and_generate_image.sh"), config.name],
                cwd=root, env=env, capture_output=True, text=True,
            )
            return result.returncode, log.read_text().splitlines(), str(config)

    def test_generation_uses_one_configuration_with_spaces(self):
        status, calls, config = self.generation_run()
        self.assertEqual(status, 0)
        self.assertEqual(calls, ["prompt_generator.py", "--config", config,
                                 "text2image.py", "--config", config])

    def test_generation_stops_if_prompt_generation_fails(self):
        status, calls, config = self.generation_run(fail=True)
        self.assertEqual(status, 9)
        self.assertEqual(calls, ["prompt_generator.py", "--config", config])

    def test_generation_requires_configuration(self):
        result = subprocess.run(["bash", str(ROOT / "generate_prompt_and_generate_image.sh")],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)

    def test_download_arguments_are_forwarded_without_network(self):
        with patch("huggingface_hub.snapshot_download", return_value="/tmp/model") as download:
            with patch("sys.argv", ["download_models.py", "--model", "facebook/dino-vits8",
                                    "--revision", "test-revision", "--local-dir", "/tmp/model"]):
                runpy.run_path(str(ROOT / "download_models.py"), run_name="__main__")
        download.assert_called_once_with(repo_id="facebook/dino-vits8",
                                         revision="test-revision", local_dir="/tmp/model")


if __name__ == "__main__":
    unittest.main()
