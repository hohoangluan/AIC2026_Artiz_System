"""Create the full-corpus ASR artifact without changing Elasticsearch."""
import argparse
import json
from pathlib import Path

from config import settings
from core.stores.elastic import ElasticStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=settings.ASR_CORPUS_PATH)
    args = parser.parse_args()
    manifest = ElasticStore().prepare_asr_corpus(args.output)
    print(json.dumps(dict(manifest, path=str(args.output)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
