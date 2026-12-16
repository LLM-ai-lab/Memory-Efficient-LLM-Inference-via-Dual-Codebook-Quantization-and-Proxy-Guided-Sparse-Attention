"""Build portable metadata without changing the local calibration run."""

import json
import shutil
from pathlib import Path, PureWindowsPath


def public_metadata(obj):
    """Drop local input references, including nested signature and token-stream paths."""
    if isinstance(obj, dict):
        return {key: public_metadata(value) for key, value in obj.items()
                if key not in {"path", "model", "train_data", "validation_data", "mtime_ns"}}
    if isinstance(obj, list):
        return [public_metadata(value) for value in obj]
    return obj


def copy_configuration(source, target):
    """Copy inference assets without embedding the tokenizer's original location."""
    if source.name not in {"config.json", "tokenizer_config.json", "generation_config.json"}:
        shutil.copy2(source, target)
        return
    config = json.loads(source.read_text(encoding="utf-8"))

    def clean(node):
        if isinstance(node, list):
            return [clean(x) for x in node]
        if not isinstance(node, dict):
            return node
        result = {}
        for key, value in node.items():
            if key in {"_name_or_path", "name_or_path", "_commit_hash"}:
                continue
            if isinstance(value, str) and key.endswith(("_file", "_dir", "_path")):
                if Path(value).is_absolute() or PureWindowsPath(value).drive or "/" in value or "\\" in value:
                    # Transformers locates bundled tokenizer assets relative to the export.
                    continue
            result[key] = clean(value)
        return result

    target.write_text(json.dumps(clean(config), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
