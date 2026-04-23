from __future__ import annotations

import argparse
from reg_app.data_io import scan_dataset_root, save_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description='Scan dataset and build manifest CSV')
    parser.add_argument('--dataset_root', required=True)
    parser.add_argument('--output_csv', required=True)
    args = parser.parse_args()
    df = scan_dataset_root(args.dataset_root)
    save_manifest(df, args.output_csv)
    print(f'Saved manifest: {args.output_csv}')
    print(df.head().to_string(index=False))


if __name__ == '__main__':
    main()
