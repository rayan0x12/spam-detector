"""Upload the trained model to the evaluation portal (HTB Academy lab).

Usage:
    python src/upload_model.py --host 10.129.20.17
    python src/upload_model.py --host localhost        # when running inside the VM
"""
import argparse
import json
from pathlib import Path

import requests

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "model" / "spam_detection_model.joblib"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="localhost", help="VM IP address (default: localhost)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}/api/upload"
    with open(args.model, "rb") as f:
        response = requests.post(url, files={"model": f}, timeout=args.timeout)

    print("Status code:", response.status_code)
    try:
        print(json.dumps(response.json(), indent=4))
    except ValueError:
        print(response.text)


if __name__ == "__main__":
    main()
