#!/usr/bin/env python
"""Verify local tokenizer lengths, including the native full-context caps."""
import argparse
from pathlib import Path
import time

import numpy as np
from transformers import AutoConfig

from sensdoc.data import DATA, SPLITS, fingerprint, records, write_json
from sensdoc.data import MODELS, load_tokenizer, model_path, tokenizer_files


def audit(data=DATA):
    start = time.monotonic()
    rows = [row for split in SPLITS for row in records('original', split, data)]
    result = {}
    counts = {r['doc_id']: {} for r in rows}
    for model, (name, cap, display) in MODELS.items():
        tokenizer = load_tokenizer(model)
        config = AutoConfig.from_pretrained(model_path(model), local_files_only=True)
        usable_positions = config.max_position_embeddings
        if config.model_type == 'xlm-roberta':
            # Position IDs start after the padding index in the local XLM-R family.
            usable_positions -= config.pad_token_id + 1
        if usable_positions != cap:
            raise ValueError(f'{display}: local config supports {usable_positions}, expected {cap}')
        sizes = []
        for i in range(0, len(rows), 128):
            texts = [row['text'] for row in rows[i:i + 128]]
            sizes.extend(map(len, tokenizer(texts, add_special_tokens=True, truncation=False,
                                            verbose=False).input_ids))
        by_language = {lang: [size for row,size in zip(rows,sizes) if row['language'] == lang]
                       for lang in sorted({r['language'] for r in rows})}
        for row, size in zip(rows, sizes):
            counts[row['doc_id']][model] = size

        def summary(vals):
            return dict(n=len(vals), median=float(np.median(vals)), p95=float(np.percentile(vals,95)),
                        max=max(vals), over_512=sum(n>512 for n in vals), over_cap=sum(n>cap for n in vals))

        result[model] = dict(path=name, display=display, cap=cap, source_model_type=config.model_type,
                             architectures=config.architectures, positions=config.max_position_embeddings,
                             usable_positions=usable_positions,
                             attention_window=getattr(config,'attention_window',None),
                             tokenizer_class=type(tokenizer).__name__, special_ids=tokenizer.all_special_ids,
                             special_count=tokenizer.num_special_tokens_to_add(), tokenizer_max_length=tokenizer.model_max_length,
                             truncation_side=tokenizer.truncation_side, tokenizer_files=tokenizer_files(model_path(model)),
                             summary=summary(sizes), by_language={lang: summary(vals) for lang, vals in by_language.items()},
                             longest=[dict(doc_id=row['doc_id'], tokens=size, language=row['language'])
                                      for row,size in sorted(zip(rows,sizes),key=lambda p:-p[1])[:5]])
    artifact = data / 'audit/tokenizer-lengths.json'
    source_hash = fingerprint([(row['doc_id'], row['text_sha256']) for row in rows])
    write_json(artifact, dict(schema_version=2, source_hash=source_hash, models=result, counts=counts,
                              includes_special_tokens=True, seconds=time.monotonic() - start))
    if any(result[name]['summary']['over_cap'] for name in ('longformer','mmbert')):
        raise RuntimeError(f'A native full-context cap was exceeded. Review {artifact}.')
    return artifact


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA)
    artifact = audit(parser.parse_args().data_root)
    print(artifact)
