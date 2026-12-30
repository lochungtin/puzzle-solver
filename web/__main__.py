"""python -m web [--port 8000] [--device auto|gpu|cpu] [--no-browser]"""

import argparse
import sys
import webbrowser

from solver.device import NoGPU

from .server import Server
from .workbench import Workbench


def main(argv=None):
    parser = argparse.ArgumentParser(prog="web", description="Solve a puzzle in the browser. Nothing leaves this computer.")
    parser.add_argument("--port", type=int, help="port to listen on; by default the first free one from 8000")
    parser.add_argument(
        "--device", choices=("auto", "gpu", "cpu"), default="auto",
        help="what to run on; auto takes the GPU if there is a usable one, else the CPU",
    )  # fmt: skip
    parser.add_argument("--no-browser", action="store_true", help="only print the address")
    args = parser.parse_args(argv)

    bench = Workbench(args.device)
    try:
        server = listen(bench, [args.port] if args.port else range(8000, 8020))
        try:
            device = bench.device()
        except NoGPU as reason:
            sys.exit(f"The GPU cannot be used: {reason}")
        if bench.note:
            print(bench.note)
        print(f"Open {server.address} in your browser. Running on the {device}. Press Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(server.address)
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        bench.close()


def listen(bench, ports):
    for port in ports:
        try:
            return Server(port, bench)
        except OSError:
            continue
    sys.exit(f"Port {ports[0]} is taken. Choose another one with --port." if len(ports) == 1 else "No free port found.")


if __name__ == "__main__":
    main()
