"""Download a selected Hugging Face model snapshot without running inference."""

import argparse
from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hugging Face model repository ID")
    parser.add_argument("--revision", default=None, help="Optional revision or commit ID")
    parser.add_argument("--local-dir", default=None, help="Optional download directory")
    args = parser.parse_args()
    # Authentication, cache location, and endpoint use huggingface_hub settings.
    path = snapshot_download(
        repo_id=args.model, revision=args.revision, local_dir=args.local_dir
    )
    print(f"Model snapshot available at: {path}")


if __name__ == "__main__":
    main()
