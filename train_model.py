"""Train the actual paper-based classification model and save it locally.

Usage: python train_model.py
       python train_model.py --force
"""
import argparse
import json

from model_runtime import train_or_load


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true', help='Rebuild models from pinned source files')
    args = parser.parse_args()
    print('Loading or training role classifiers using the pinned public dataset...', flush=True)
    _, metadata = train_or_load(force=args.force)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    print('\nSuccess: local trained models are ready for Streamlit.')


if __name__ == '__main__':
    main()
