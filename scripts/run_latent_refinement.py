import argparse
import json
from pathlib import Path
import sys

from jupyter_client import KernelManager


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--notebook", default="latent_gradient_alignment",
        choices=("latent_gradient_alignment", "latent_residual_clustering"),
    )
    args = parser.parse_args()
    path = root / "src/experimental" / f"{args.notebook}.ipynb"
    notebook = json.loads(path.read_text())
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv = [
        sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}",
    ]
    manager.start_kernel(cwd=str(root))
    client = manager.blocking_client()
    client.start_channels()
    try:
        client.wait_for_ready(timeout=60)
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            cell["outputs"] = []
            print(f"Executing {cell['id']}", flush=True)
            message_id = client.execute("".join(cell["source"]))
            failed = False
            while True:
                message = client.get_iopub_msg(timeout=3600)
                if message["parent_header"].get("msg_id") != message_id:
                    continue
                kind = message["msg_type"]
                content = message["content"]
                if kind == "status" and content["execution_state"] == "idle":
                    break
                if kind == "execute_input":
                    cell["execution_count"] = content["execution_count"]
                elif kind == "stream":
                    cell["outputs"].append({"output_type": kind, **content})
                    print(content["text"], end="", flush=True)
                elif kind in ("display_data", "execute_result"):
                    output = {"output_type": kind, "data": content["data"], "metadata": content["metadata"]}
                    if kind == "execute_result":
                        output["execution_count"] = content["execution_count"]
                    cell["outputs"].append(output)
                elif kind == "error":
                    cell["outputs"].append({"output_type": kind, **content})
                    print("\n".join(content["traceback"]), flush=True)
                    failed = True
            path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
            if failed:
                raise RuntimeError(f"Notebook cell failed: {cell['id']}")
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)
    print("Notebook completed in a fresh kernel.", flush=True)


if __name__ == "__main__":
    main()
