"""Start vLLM server + expose via ngrok tunnel. Keep cell running.

Usage (in Colab cell):
  !python scripts/colab_serve.py

Or override model:
  !MODEL=Qwen/Qwen2.5-3B-Instruct python scripts/colab_serve.py

The cell will block, keeping the server alive. Copy the printed PUBLIC URL,
then on your Mac:
  python -m scripts.run_eval_against_endpoint \\
    --base-url <PUBLIC_URL> --model <MODEL>

Press the stop button on the Colab cell to shut down cleanly.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

DEFAULT_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
PORT = 8000
HEALTH_TIMEOUT_S = 300


def wait_for_health(port: int, timeout_s: int) -> None:
    deadline = time.time() + timeout_s
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            with urlopen(f"http://localhost:{port}/v1/models", timeout=2) as resp:
                if resp.status == 200:
                    elapsed = int(timeout_s - (deadline - time.time()))
                    print(f"vLLM ready (took ~{elapsed}s)")
                    return
        except Exception as e:
            last_err = e
        time.sleep(3)
    raise RuntimeError(f"vLLM did not become healthy in {timeout_s}s; last_err={last_err}")


def main() -> int:
    model = os.environ.get("MODEL", DEFAULT_MODEL)
    ngrok_token = os.environ.get("NGROK_AUTH_TOKEN")
    if not ngrok_token:
        print("ERROR: NGROK_AUTH_TOKEN not set", file=sys.stderr)
        return 1

    print(f"Starting vLLM with model={model} on port={PORT}")
    print("(model download + load takes 3-5 min on T4 the first time)")
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            model,
            "--port",
            str(PORT),
            "--max-model-len",
            "4096",
            "--enable-prefix-caching",
            "--gpu-memory-utilization",
            "0.85",
            "--dtype",
            "half",
        ],
    )

    try:
        wait_for_health(PORT, HEALTH_TIMEOUT_S)
    except Exception as e:
        server.terminate()
        server.wait(timeout=10)
        print(f"FATAL: {e}", file=sys.stderr)
        return 2

    from pyngrok import conf, ngrok

    conf.get_default().auth_token = ngrok_token
    tunnel = ngrok.connect(PORT, "http")
    public_url = tunnel.public_url

    print("\n" + "=" * 60)
    print(f"PUBLIC URL: {public_url}")
    print(f"MODEL:      {model}")
    print("=" * 60)
    print("\nOn your Mac, run:")
    print(
        f"  python -m scripts.run_eval_against_endpoint \\\n"
        f"    --base-url {public_url} \\\n"
        f"    --model {model} \\\n"
        f"    --engine-version vllm-0.7.0"
    )
    print("\nPress the Colab cell stop button to shut down.\n")

    def _shutdown(signum: int, frame: object) -> None:
        print("\nShutting down...")
        ngrok.disconnect(public_url)
        ngrok.kill()
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    server.wait()
    return server.returncode or 0


if __name__ == "__main__":
    raise SystemExit(main())
