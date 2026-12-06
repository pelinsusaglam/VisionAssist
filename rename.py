import argparse
import glob
import os
import sys
import uuid
from typing import List, Optional, Sequence, Tuple


def rename_files_sequentially(
    directory: str = "dataset/labels",
    extension: str = ".txt",
    start_number: int = 1,
    dry_run: bool = False,
) -> int:
    if not os.path.isdir(directory):
        print(f"Error: Directory '{directory}' does not exist.", file=sys.stderr)
        return 1

    ext = extension if extension.startswith(".") else f".{extension}"
    pattern = os.path.join(directory, f"*{ext}")
    files = sorted(glob.glob(pattern))

    if not files:
        print(f"No '{ext}' files found in '{directory}'.")
        return 0

    targets: List[Tuple[str, str]] = [
        (old_path, os.path.join(directory, f"{idx}{ext}"))
        for idx, old_path in enumerate(files, start=start_number)
    ]

    if dry_run:
        for old_path, new_path in targets:
            print(f"[DRY RUN] {old_path} -> {new_path}")
        return 0

    # İki aşamalı yeniden adlandırma: mevcut hedef isimlerle çakışmayı ve veri kaybını önler
    temp_token = uuid.uuid4().hex[:8]
    staged: List[Tuple[str, str, str]] = []
    for idx, (old_path, final_path) in enumerate(targets):
        temp_path = os.path.join(directory, f".__tmp_{temp_token}_{idx}{ext}")
        os.rename(old_path, temp_path)
        staged.append((old_path, temp_path, final_path))

    for old_path, temp_path, final_path in staged:
        os.rename(temp_path, final_path)
        print(f"{old_path} dosyası {final_path} olarak yeniden adlandırıldı.")

    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Safely rename dataset files sequentially.")
    parser.add_argument("--dir", default="dataset/labels", help="Target directory. Default: dataset/labels")
    parser.add_argument("--ext", default=".txt", help="File extension to rename. Default: .txt")
    parser.add_argument("--start", type=int, default=1, help="Starting index. Default: 1")
    parser.add_argument("--dry-run", action="store_true", help="Preview renames without modifying files.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return rename_files_sequentially(
        directory=args.dir,
        extension=args.ext,
        start_number=args.start,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    sys.exit(main())
