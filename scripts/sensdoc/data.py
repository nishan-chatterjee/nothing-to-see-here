"""Source records, overlap evidence and reproducible SensDoc partitions."""
from collections import Counter, defaultdict
import hashlib
from functools import lru_cache
from itertools import combinations
from math import comb
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/sensDoc'
LABELS = ('public', 'internal', 'confidential', 'restricted')
PROTOCOLS = ('original', 'clean')
STRATEGIES = ('doc-structure-chunks', 'semantic-chunks', 'llm-chunks')
SPLITS = ('train', 'test')
WORD = re.compile(r'\w+', re.UNICODE)
SOURCE_FILENAME = re.compile(
    r'(?P<model>[^_]+)_(?P<language>en|fr)_'
    r'(?P<label>public|internal|confidential|restricted)'
    r'(?:_(?P<guideline>guideline))?(?:_(?P<number>[0-9]+))?\.txt'
)


# Encoder metadata shared by preprocessing, training and analysis.

MODELS = {
    'bert': ('bert-base-multilingual-uncased', 512, 'BERT'),
    'xlmr': ('xlm-roberta-base', 512, 'XLM-R'),
    'mdeberta': ('mdeberta-v3-base', 512, 'mDeBERTa'),
    'longformer': ('longformer-base', 4096, 'Longformer'),
    'mmbert': ('mmBERT-base', 8192, 'mmBERT'),
}
ENCODER_COLORS = {
    'bert': '#335c81',
    'xlmr': '#dc9348',
    'mdeberta': '#329482',
    'longformer': '#a55e79',
    'mmbert': '#8d79aa',
}
CHUNK_MODELS = ('bert', 'xlmr', 'mdeberta')
CONTEXTS = {name: ('truncated', *(STRATEGIES if name in CHUNK_MODELS else ('full-context',)))
            for name in MODELS}
SEEDS = (1729, 6174, 8191)


def model_path(name):
    return ROOT / 'models' / MODELS[name][0]


def context_cap(name, context):
    if context not in CONTEXTS[name]:
        raise ValueError(f'Unsupported context {context} for {name}')
    return MODELS[name][1] if context == 'full-context' else 512


def load_tokenizer(name):
    from transformers import AutoTokenizer

    # These local tokenizer configs can trigger a Mistral warning even though
    # they use a different architecture. Keep their saved pre-tokenizers.
    options = {'fix_mistral_regex': False} if name in ('bert', 'mdeberta', 'longformer') else {}
    tokenizer = AutoTokenizer.from_pretrained(model_path(name), local_files_only=True, **options)
    tokenizer.truncation_side = 'right'
    return tokenizer


def tokenizer_files(path):
    names = ('tokenizer', 'special_tokens', 'added_tokens', 'vocab', 'merges', 'spm', 'sentencepiece', 'chat_template')
    return {f.name: file_sha(f) for f in sorted(path.iterdir()) if f.is_file() and f.name.startswith(names)}


@lru_cache(maxsize=None)
def checkpoint_identity(path: Path):
    files = {f.name: file_sha(f) for f in sorted(path.iterdir())
             if f.is_file() and (f.name in ('config.json', 'modules.json', 'sentence_bert_config.json',
                                           'config_sentence_transformers.json')
                                 or f.suffix in ('.safetensors', '.bin') and
                                 f.name.startswith(('model', 'pytorch_model')))}
    files.update(tokenizer_files(path))
    pooling = path / '1_Pooling/config.json'
    if pooling.is_file():
        files['1_Pooling/config.json'] = file_sha(pooling)
    return {'path': str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
            'files': files, 'sha256': fingerprint(files)}


BASELINE = ROOT / 'outputs/baseline'
SMOKE = ROOT / 'outputs/baseline-smoke'
DEFAULT_MANIFEST = BASELINE / 'experiment-manifest.json'


def model_input_path(protocol, context, split, data=DATA):
    return representation_path(protocol, context if context in STRATEGIES else 'complete', split, data)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fingerprint(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode())


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value, *, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, encoding='utf-8', delete=False) as file:
        tmp = Path(file.name)
        try:
            json.dump(value, file, ensure_ascii=False, allow_nan=False, indent=None if compact else 2,
                      separators=(',', ':') if compact else None)
            file.write('\n')
            file.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def identity(split, filename, text):
    source = Path(filename)
    if split not in SPLITS or source.parent.as_posix() != split or filename != f'{split}/{source.name}':
        raise ValueError(f'Expected a source-relative filename in {split}: {filename}')
    return {
        'doc_id': sha(f'sensdoc/dataset_iii/v1\0{filename}'.encode('utf-8'))[:24],
        'source_split': split,
        'text_sha256': sha(text.encode()),
        'normalized_sha256': sha(normalized(text).encode()),
    }


def representation_path(protocol, representation, split, data=DATA):
    return data / protocol / representation / f'{split}.json'


def records(protocol, split, data=DATA):
    rows = read_json(representation_path(protocol, 'complete', split, data))
    for row in rows:
        expected = identity(split, row['filename'], row['text'])
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f'Invalid record identity: {row["filename"]}')
    if len({r['doc_id'] for r in rows}) != len(rows):
        raise ValueError(f'Duplicate document identity in {protocol}/{split}')
    return rows


def verify_raw(split, rows, data=DATA):
    folder = data / 'raw' / split
    if {p.name for p in folder.iterdir()} != {Path(r['filename']).name for r in rows}:
        raise ValueError(f'Raw and JSON membership differs in {folder}')
    for row in rows:
        source = data / 'raw' / row['filename']
        if not source.is_file() or source.is_symlink() or file_sha(source) != row['text_sha256']:
            raise ValueError(f'Raw text does not match JSON bytes: {source}')


def source_record(path, split):
    match = SOURCE_FILENAME.fullmatch(path.name)
    if path.is_symlink() or not path.is_file() or match is None:
        raise ValueError(f'Unrecognised source file: {split}/{path.name}')
    fields = match.groupdict()
    filename = f'{split}/{path.name}'
    text = path.read_bytes().decode('utf-8')
    return {
        'filename': filename, 'language': fields['language'], 'model': fields['model'],
        'label': fields['label'], 'guideline': fields['guideline'] is not None,
        'random-number': fields['number'], 'text': text, **identity(split, filename, text),
    }


def transform_release(data=DATA):
    raw = data / 'raw'
    if not (raw / 'paper.pdf').is_file():
        raise FileNotFoundError(raw / 'paper.pdf')
    corpus, summary = {}, {}
    for split in SPLITS:
        folder = raw / split
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError(f'Expected a directory of source text files: {folder}')
        rows, malformed = [], []
        for path in sorted(folder.iterdir()):
            try:
                rows.append(source_record(path, split))
            except ValueError as problem:
                malformed.append((path.name, str(problem)))
        if malformed:
            raise ValueError(f'{len(malformed)} malformed {split} records; first examples: {malformed[:10]}')
        if not rows:
            raise ValueError(f'No source documents in {folder}')
        word_counts = [len(WORD.findall(normalized(row['text']))) for row in rows]
        corpus[split] = rows
        summary[split] = {
            'Source files': len(rows), 'JSON records': len(rows), 'Malformed': len(malformed),
            'Empty or whitespace': sum(not row['text'].strip() for row in rows),
            'Fewer than 5 words': sum(count < 5 for count in word_counts),
            'Fewer than 20 words': sum(count < 20 for count in word_counts),
            'No numeric suffix': sum(row['random-number'] is None for row in rows),
        }
    all_rows = corpus['train'] + corpus['test']
    if len({row['doc_id'] for row in all_rows}) != len(all_rows):
        raise ValueError('Document IDs collide across the supplied source files')
    for split, rows in corpus.items():
        write_json(representation_path('original', 'complete', split, data), rows)
        if records('original', split, data) != rows:
            raise ValueError(f'JSON round-trip differs for {split}')
        verify_raw(split, rows, data)
    return summary

# Overlap evidence and group-aware policy comparisons.

WIDTH = 5
EXPORT_FLOOR = .50
SPLIT_SEED = 42
VALIDATION_FRACTION = .10
PAIR_TYPES = ('train–test', 'train–train', 'test–test')
FIELDS = ('label', 'language', 'model')
RECOMMENDED = 'Normalised + reviewed revisions'


def shingles(text, width=WIDTH):
    words = WORD.findall(normalized(text))
    return len(words), Counter(zip(*(words[offset:] for offset in range(width))))


def shingle_matrix(counters):
    import numpy as np
    from scipy.sparse import csr_matrix

    # One binary feature per occurrence rank. A shingle appearing three times
    # in A and twice in B contributes two to the dot product.
    vocabulary = {}
    indices, pointers = [], [0]
    for counts in counters:
        for gram, count in counts.items():
            indices.extend(vocabulary.setdefault((gram, rank), len(vocabulary)) for rank in range(count))
        pointers.append(len(indices))
    matrix = csr_matrix((np.ones(len(indices), dtype=np.int32), indices, pointers),
                        shape=(len(counters), len(vocabulary)))
    matrix.sort_indices()
    return matrix


def ratio(a, b):
    return min(a, b) / max(a, b) if max(a, b) else None


def overlap_scores(common, a_count, b_count):
    left = common / a_count if a_count else None
    right = common / b_count if b_count else None
    union = a_count + b_count - common
    return {
        'containment': [left, right],
        'min_containment': min(left, right) if left is not None and right is not None else None,
        'max_containment': max(left, right) if left is not None and right is not None else None,
        'jaccard': common / union if union else None,
    }


def scan(rows, forced=()):
    import numpy as np

    """Count every positive shingle intersection and keep high-scoring or equal pairs."""
    n_train = sum(row['source_split'] == 'train' for row in rows)
    if [row['source_split'] for row in rows] != ['train'] * n_train + ['test'] * (len(rows) - n_train):
        raise ValueError('Pass source training records followed by source test records')
    n_test = len(rows) - n_train
    views = [normalized(row['text']) for row in rows]
    word_counts, counters = zip(*(shingles(row['text']) for row in rows))
    char_counts = [len(row['text']) for row in rows]
    matrix = shingle_matrix(counters)
    lengths = np.diff(matrix.indptr)
    nonempty_train = int(np.count_nonzero(lengths[:n_train]))
    nonempty_test = int(np.count_nonzero(lengths[n_train:]))
    denominators = (n_train * n_test, comb(n_train, 2), comb(n_test, 2))
    defined = (nonempty_train * nonempty_test, comb(nonempty_train, 2), comb(nonempty_test, 2))
    positive = Counter()
    best_cross_direction = np.zeros(len(rows), dtype=float)
    selected = {}

    def add(a, b, common):
        a, b, common = int(a), int(b), int(common)
        left, right = rows[a], rows[b]
        counts = [int(lengths[a]), int(lengths[b])]
        words = [word_counts[a], word_counts[b]]
        chars = [char_counts[a], char_counts[b]]
        set_common = len(counters[a].keys() & counters[b].keys())
        set_counts = [len(counters[a]), len(counters[b])]
        selected[a, b] = {
            'a': a, 'b': b, 'comparison': '–'.join((left['source_split'], right['source_split'])),
            'exact': left['text'] == right['text'], 'normalized_equal': views[a] == views[b],
            'word_counts': words, 'character_counts': chars, 'word_ratio': ratio(*words),
            'character_ratio': ratio(*chars), 'shingle_counts': counts, 'matched_shingles': common,
            **overlap_scores(common, *counts),
            'set': {'matched_shingles': set_common, 'shingle_counts': set_counts,
                    **overlap_scores(set_common, *set_counts)},
        }

    transposed = matrix.T.tocsr()
    for start in range(0, len(rows), 128):
        hits = (matrix[start:start + 128] @ transposed).tocoo()
        left = hits.row + start
        right = hits.col
        unordered = left < right
        a, b, matches = left[unordered], right[unordered], hits.data[unordered]
        cross = (a < n_train) & (b >= n_train)
        within_train = b < n_train
        positive['train–test'] += int(cross.sum())
        positive['train–train'] += int(within_train.sum())
        positive['test–test'] += int((a >= n_train).sum())
        np.maximum.at(best_cross_direction, a[cross], matches[cross] / lengths[a[cross]])
        np.maximum.at(best_cross_direction, b[cross], matches[cross] / lengths[b[cross]])
        keep = matches >= EXPORT_FLOOR * np.minimum(lengths[a], lengths[b])
        for pair in zip(a[keep], b[keep], matches[keep]):
            add(*pair)

    # Equality has its own channel, even when both documents have zero shingles.
    by_text = defaultdict(list)
    for index, view in enumerate(views):
        by_text[view].append(index)
    equality = {pair for group in by_text.values() for pair in combinations(group, 2)}
    for a, b in (equality | set(forced)) - selected.keys():
        add(a, b, matrix[a].multiply(matrix[b]).sum())

    pairs = [selected[key] for key in sorted(selected)]
    coverage = {
        group: {'possible_pairs': possible, 'at_least_one_shared_shingle': positive[group],
                'zero_shared_shingles': possible - positive[group],
                'at_least_one_document_without_shingles': possible - both,
                'exported_pairs': sum(pair['comparison'] == group for pair in pairs)}
        for group, possible, both in zip(PAIR_TYPES, denominators, defined)
    }
    return pairs, coverage, best_cross_direction, matrix, counters


def verify_sample(rows):
    import numpy as np

    """Compare every pair in a seeded corpus sample and a separate adversarial fixture."""
    rng = np.random.default_rng(SPLIT_SEED)
    sample = []
    for split in SPLITS:
        pool = [row for row in rows if row['source_split'] == split]
        sample.extend(pool[index] for index in sorted(rng.choice(len(pool), min(20, len(pool)), replace=False)))

    adversarial = [
        '', '  ', 'Café !', 'CAFE\u0301\t!', 'Cafe !', 'café ?',
        'a a a a a a a a', 'a a a a a a', 'a a a a a a ',
        'À l’école, la santé et la sécurité priment.',
        'À L’ÉCOLE — LA SANTÉ ET LA SÉCURITÉ PRIMENT !',
        'a b c d e f',
        'un titre avant a b c d e f puis du texte non partagé avec le court extrait',
        '',
    ]
    fixture = [{'text': text, 'source_split': 'train' if index < 7 else 'test'}
               for index, text in enumerate(adversarial)]
    results = {}
    for name, documents in (('seeded_release_sample', sample), ('adversarial_fixture', fixture)):
        retained, coverage, best, matrix, _ = scan(documents)
        retained = {(pair['a'], pair['b']): pair for pair in retained}
        shared_matrix = (matrix @ matrix.T).toarray()
        # A direct Counter intersection provides the reference without the sparse construction.
        counts = [Counter(tuple(words[i:i + WIDTH]) for i in range(len(words) - WIDTH + 1))
                  for words in (WORD.findall(normalized(row['text'])) for row in documents)]
        expected_positive = Counter()
        best_reference = np.zeros(len(documents))
        checked = 0
        for a, b in combinations(range(len(documents)), 2):
            left, right = counts[a], counts[b]
            shared = sum((left & right).values())
            split_a, split_b = [documents[i]['source_split'] for i in (a, b)]
            score = overlap_scores(shared, sum(left.values()), sum(right.values()))
            equal = normalized(documents[a]['text']) == normalized(documents[b]['text'])
            pair = retained.get((a, b))
            should_retain = equal or (score['max_containment'] or 0) >= EXPORT_FLOOR
            if (shared_matrix[a, b] != shared or bool(pair) != should_retain
                    or pair and (pair['matched_shingles'] != shared or pair['normalized_equal'] != equal
                                 or any(pair[key] != value for key, value in score.items()))):
                raise AssertionError(f'Indexed overlap differs from brute force on {name} pair {(a, b)}')
            expected_positive[f'{split_a}–{split_b}'] += shared > 0
            if split_a != split_b:
                for index, value in zip((a, b), score['containment']):
                    best_reference[index] = max(best_reference[index], value or 0)
            checked += 1
        if not np.allclose(best, best_reference) or any(
            coverage[k]['at_least_one_shared_shingle'] != expected_positive[k] for k in PAIR_TYPES
        ):
            raise AssertionError(f'Indexed denominator summary differs on {name}')
        results[name] = {'documents': len(documents), 'pairs': checked}

    lookup = {(pair['a'], pair['b']): pair for pair in scan(fixture)[0]}
    assert lookup[0, 1]['normalized_equal'] and lookup[0, 1]['containment'] == [None, None]
    assert lookup[0, 13]['exact'] and lookup[0, 13]['jaccard'] is None
    assert lookup[2, 3]['normalized_equal'] and not lookup[2, 3]['exact']
    assert (2, 4) not in lookup and (2, 5) not in lookup
    assert lookup[7, 8]['matched_shingles'] == 2 and lookup[7, 8]['set']['matched_shingles'] == 1
    assert lookup[9, 10]['max_containment'] == 1 and not lookup[9, 10]['normalized_equal']
    assert lookup[11, 12]['containment'][0] == 1 and lookup[11, 12]['min_containment'] < .5
    return results


def distribution(rows):
    return {'size': len(rows), **{
        field: dict(sorted(Counter(row[field] for row in rows).items())) for field in FIELDS
    }}


def pair_summary(rows, pairs):
    result = {}
    for group in PAIR_TYPES:
        matches = [pair for pair in pairs if pair['comparison'] == group]
        documents = defaultdict(set)
        agreement = {field: {'same_pairs': 0, 'different_pairs': 0} for field in FIELDS}
        statuses = {field: defaultdict(set) for field in FIELDS}
        for pair in matches:
            a, b = pair['a'], pair['b']
            for index in (a, b):
                documents[rows[index]['source_split']].add(index)
            for field in FIELDS:
                status = 'same' if rows[a][field] == rows[b][field] else 'different'
                agreement[field][f'{status}_pairs'] += 1
                for index in (a, b):
                    statuses[field][status, rows[index]['source_split']].add(index)
        for field in FIELDS:
            for status in ('same', 'different'):
                agreement[field][f'{status}_documents'] = {
                    split: len(statuses[field][status, split]) for split in SPLITS
                }
        result[group] = {
            'pairs': len(matches), 'documents': {split: len(documents[split]) for split in SPLITS},
            'agreement': agreement,
            'distribution': {split: distribution([rows[i] for i in sorted(documents[split])])
                             for split in SPLITS},
        }
    return result


def meets(pair, metric, floor, word_cut=0, char_cut=0):
    return ((pair[metric] or 0) >= floor
            and (pair['word_ratio'] or 0) >= word_cut
            and (pair['character_ratio'] or 0) >= char_cut)


def threshold_sweep(rows, pairs):
    for metric in ('max_containment', 'min_containment', 'jaccard'):
        for floor in (.50, .60, .70, .80, .90, 1.):
            for word_cut, char_cut in ((0, 0), (.5, 0), (.75, 0), (.9, 0),
                                       (0, .5), (0, .75), (0, .9), (.75, .75), (.9, .9)):
                matches = [pair for pair in pairs if meets(pair, metric, floor, word_cut, char_cut)]
                groups = pair_summary(rows, matches)
                yield {
                    'metric': metric, 'floor': floor, 'word_ratio': word_cut, 'character_ratio': char_cut,
                    'counts': {group: {'pairs': summary['pairs'], **summary['documents'],
                                       'label_conflicts': summary['agreement']['label']['different_pairs']}
                               for group, summary in groups.items()},
                }


def group_documents(size, links):
    roots = list(range(size))

    def root(index):
        while roots[index] != index:
            roots[index] = roots[roots[index]]
            index = roots[index]
        return index

    for a, b in links:
        left, right = sorted((root(a), root(b)))
        roots[right] = left
    groups = defaultdict(list)
    for index in range(size):
        groups[root(index)].append(index)
    return dict(groups)


def split_train(pool, rows, group_for):
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    labels = [rows[index]['label'] for index in pool]
    groups = [group_for[index] for index in pool]
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SPLIT_SEED)
    target = {field: Counter(rows[index][field] for index in pool) for field in FIELDS}

    def discrepancy(indices):
        selection = [rows[pool[i]] for i in indices]
        total = abs(len(selection) / len(pool) - VALIDATION_FRACTION)
        for field, weight in zip(FIELDS, (4, 1, 1)):
            observed = Counter(row[field] for row in selection)
            total += weight * sum(abs(observed[key] - value * VALIDATION_FRACTION)
                                  for key, value in target[field].items()) / len(pool)
        return total

    fit, val = min(splitter.split(np.zeros(len(pool)), labels, groups),
                   key=lambda fold: (discrepancy(fold[1]), tuple(fold[1])))
    return [pool[i] for i in fit], [pool[i] for i in val]


def partition_roles(rows, links, equivalent):
    """Keep the supplied test set and apply the chosen links to the training pool."""
    groups = group_documents(len(rows), links)
    group_for = {member: key for key, members in groups.items() for member in members}
    train = [i for i, row in enumerate(rows) if row['source_split'] == 'train']
    test = [i for i, row in enumerate(rows) if row['source_split'] == 'test']
    test_groups = {group_for[index] for index in test}
    removed = {i: 'Group touches test' for i in train if group_for[i] in test_groups}

    if equivalent:
        equivalent_groups = defaultdict(list)
        for i in train:
            if i not in removed:
                equivalent_groups[rows[i][equivalent]].append(i)
        for members in equivalent_groups.values():
            if len({rows[i]['label'] for i in members}) > 1:
                removed.update(dict.fromkeys(members, 'Conflicting equivalent labels'))
            else:
                removed.update(dict.fromkeys(members[1:], 'Equivalent training copy'))

    pool = [i for i in train if i not in removed]
    fit, val = split_train(pool, rows, group_for)
    roles = {i: name for name, indices in (('fit', fit), ('validation', val), ('test', test)) for i in indices}
    crossing = [(a, b) for a, b in links if a in roles and b in roles and roles[a] != roles[b]]
    if crossing:
        raise AssertionError(f'A proposed duplicate link crosses roles: {crossing[:3]}')
    return groups, group_for, removed, pool, fit, val, test


def preview(rows, candidates, links, equivalent):
    """Simulate removals, keep the supplied test set and assign tentative fitting roles."""
    groups, group_for, removed, pool, fit, val, test = partition_roles(rows, links, equivalent)
    train = [i for i, row in enumerate(rows) if row['source_split'] == 'train']
    test_groups = {group_for[index] for index in test}
    roles = {i: name for name, indices in (('fit', fit), ('validation', val), ('test', test)) for i in indices}
    edge_count = Counter(group_for[a] for a, _ in links)
    multi = sorted((g for g in groups if len(groups[g]) > 1), key=lambda g: (-len(groups[g]), g))
    chained = [g for g in multi if edge_count[g] < comb(len(groups[g]), 2)]
    conflicts = [g for g in multi if len({rows[i]['label'] for i in groups[g]}) > 1]
    near_edges = [(a, b) for a, b in links if rows[a]['normalized_sha256'] != rows[b]['normalized_sha256']]
    return {
        'accepted_links': len(links), 'near_links': len(near_edges), 'all_groups': len(groups),
        'non_singleton_groups': len(multi), 'chained_groups': len(chained),
        'conflicting_groups': len(conflicts),
        'groups_with_multiple_test_records': sum(sum(roles.get(i) == 'test' for i in groups[g]) > 1 for g in multi),
        'groups_touching_train_and_test': len({group_for[i] for i in train} & test_groups),
        'training_removals': distribution([rows[i] for i in removed]),
        'removals_by_reason': dict(Counter(removed.values())),
        'retained_below_rule_crossing_pairs': sum(
            pair['a'] in roles and pair['b'] in roles and roles[pair['a']] != roles[pair['b']]
            for pair in candidates),
        'partitions': {name: distribution([rows[i] for i in indices]) for name, indices in
                       [('training_pool', pool), ('fit', fit), ('validation', val), ('test', test)]},
        'largest_groups': [
            {'files': [rows[i]['filename'] for i in groups[g]], 'links': edge_count[g],
             'possible_links': comb(len(groups[g]), 2)}
            for g in dict.fromkeys(multi[:5] + chained[:5] + conflicts[:5])
        ],
        'removed_files': {rows[i]['filename']: reason for i, reason in sorted(removed.items())},
    }


def candidates_for_review(data, rows):
    path = data / 'audit/overlap/review.json'
    if not path.is_file():
        return {}, {}
    index = {row['filename']: i for i, row in enumerate(rows)}
    manifest = read_json(path)
    review = {}
    for item in manifest['examples']:
        key = tuple(sorted(index[name] for name in item['files']))
        if len(key) != 2 or key[0] == key[1] or key in review:
            raise ValueError(f'Invalid or repeated reviewed pair: {item["files"]}')
        review[key] = {field: value for field, value in item.items() if field != 'files'}
    return review, {key: manifest[key] for key in ('method', 'coverage')}


def proposals(rows, pairs, review):
    definitions = [
        ('Byte equality', 'Raw text equality', 'text_sha256', lambda pair: pair['exact']),
        ('Normalised equality', 'Equality after NFKC, casefold and whitespace collapse',
         'normalized_sha256', lambda pair: pair['normalized_equal']),
        ('Historical cut', 'Normalised equality or maximum containment ≥80% and word ratio ≥0.50',
         'normalized_sha256', lambda pair: pair['normalized_equal'] or meets(pair, 'max_containment', .8, .5)),
        ('Reciprocal cut', 'Normalised equality or minimum containment ≥80% and both length ratios ≥0.75',
         'normalized_sha256', lambda pair: pair['normalized_equal'] or meets(pair, 'min_containment', .8, .75, .75)),
        ('Jaccard cut', 'Normalised equality or Jaccard ≥70% and both length ratios ≥0.75',
         'normalized_sha256', lambda pair: pair['normalized_equal'] or meets(pair, 'jaccard', .7, .75, .75)),
        (RECOMMENDED, 'Normalised equality and the explicitly reviewed likely revisions only',
         'normalized_sha256', lambda pair: pair['normalized_equal'] or
         review.get((pair['a'], pair['b']), {}).get('category') == 'likely near duplicate'),
    ]
    result = {}
    for name, description, equivalent, eligible in definitions:
        accepted = [pair for pair in pairs if eligible(pair)]
        links = [(pair['a'], pair['b']) for pair in accepted]
        result[name] = {
            'rule': description, 'pair_summary': pair_summary(rows, accepted),
            **preview(rows, pairs, links, equivalent),
        }
    return result


def run_overlap(data=DATA):
    import numpy as np

    rows = [row for split in SPLITS for row in records('original', split, data)]
    source_hash = fingerprint([(row['doc_id'], row['text_sha256']) for row in rows])
    lengths_path = data / 'audit/tokenizer-lengths.json'
    length_report = read_json(lengths_path) if lengths_path.exists() else None
    if length_report and (length_report['source_hash'] != source_hash
                          or set(length_report['counts']) != {row['doc_id'] for row in rows}):
        raise ValueError('Tokenizer lengths describe a different source. Run the tokenizer audit again.')
    token_lengths = length_report['counts'] if length_report else {}
    review, review_scope = candidates_for_review(data, rows)
    pairs, coverage, maxima, matrix, counters = scan(rows, forced=review)
    del matrix, counters
    views = {
        'byte_exact': [pair for pair in pairs if pair['exact']],
        'normalized_only': [pair for pair in pairs if pair['normalized_equal'] and not pair['exact']],
        'partial_above_floor': [pair for pair in pairs if not pair['normalized_equal']
                                and (pair['max_containment'] or 0) >= EXPORT_FLOOR],
        'reported': pairs,
    }
    policy_previews = proposals(rows, pairs, review)
    severity = {}
    for split in SPLITS:
        values = np.asarray([value for row, value in zip(rows, maxima) if row['source_split'] == split])
        counts = np.histogram(values, bins=[0, .5, .6, .7, .8, .9, 1., 1.01])[0]
        severity[split] = {
            'no_positive_shingles': int((values == 0).sum()),
            'bins': dict(zip(('<50%', '50–<60%', '60–<70%', '70–<80%', '80–<90%', '90–<100%', '100%'),
                             map(int, counts))),
        }

    context = {row['doc_id']: {**row, 'encoder_tokens': token_lengths.get(row['doc_id'])}
               for row in (rows[index] for index in sorted({p[side] for p in pairs for side in ('a', 'b')}))}
    exported = []
    for pair in pairs:
        left, right = (rows[pair[side]] for side in ('a', 'b'))
        ids = [left['doc_id'], right['doc_id']]
        review_item = review.get((pair['a'], pair['b']))
        token_ratios = {key: ratio(token_lengths[ids[0]][key], token_lengths[ids[1]][key])
                        for key in token_lengths.get(ids[0], {})}
        exported.append({
            'doc_ids': ids,
            'files': [left['filename'], right['filename']],
            **{key: value for key, value in pair.items() if key not in ('a', 'b')},
            'encoder_token_ratios': token_ratios,
            'same_label': left['label'] == right['label'], 'same_language': left['language'] == right['language'],
            'same_generator': left['model'] == right['model'], 'review': review_item,
            'proposed_duplicate': pair['normalized_equal'] or
            bool(review_item and review_item['category'] == 'likely near duplicate'),
        })
    report = {
        'schema_version': 3,
        'source_hash': source_hash,
        'method': {
            'normalization': 'NFKC, Unicode casefold, then collapse Unicode whitespace. Accents stay.',
            'word_tokenization': r'Unicode \w+',
            'width_words': WIDTH, 'export_minimum_max_containment': EXPORT_FLOOR,
            'export_exceptions': 'Exact and normalised equality, plus any named review examples',
            'pair_orientation': 'Train first and test second across splits. Within a split, order by source filename.',
            'zero_shingles': 'Directional score with zero denominator is null. Min/max need both directions. Jaccard is null for an empty union.',
            'token_counts': 'If available, encoder counts include special tokens and use no truncation.',
        },
        'coverage': coverage,
        'brute_force_check': verify_sample(rows),
        'supplied_distributions': {split: distribution([row for row in rows if row['source_split'] == split])
                                   for split in SPLITS},
        'cross_split_best_own_containment': severity,
        'pair_views': {name: pair_summary(rows, view) for name, view in views.items()},
        'threshold_sweep': list(threshold_sweep(rows, pairs)),
        'manual_review': {
            **review_scope, 'reviewed_pairs': len(review),
            'categories': dict(Counter(item['category'] for item in review.values())),
            'unreviewed_exported_pairs': len(pairs) - len(review),
        },
        'preview_method': {
            'status': 'Pending approval', 'recommended_policy': RECOMMENDED,
            'test_handling': 'Keep every supplied test document and group repeats for later resampling.',
            'equivalent_training_handling': 'Unless a group touches test, keep the first source filename for same-label equivalents, quarantine every training member of conflicting equivalent labels.',
            'near_training_handling': 'Keep distinct revisions in a shared group unless the group touches test.',
            'validation': {'seed': SPLIT_SEED, 'target_fraction': VALIDATION_FRACTION,
                           'assignment': 'Best of ten seeded stratified grouped folds by validation size and marginal discrepancy, weighted 4:1:1 for sensitivity, language and generating model.'},
        },
        'policy_previews': policy_previews,
        'pairs': exported,
        'documents': context,
    }
    write_json(data / 'audit/overlap.json', report)
    return report


# Frozen partition materialization.

def freeze_partitions(report, data=DATA):
    audit = data / 'audit'
    approval_path = audit / 'overlap/approval.json'
    approval = read_json(approval_path)
    supplied = {split: records('original', split, data) for split in SPLITS}
    for split, source in supplied.items():
        verify_raw(split, source, data)
    rows = supplied['train'] + supplied['test']
    source_hash = fingerprint([(row['doc_id'], row['text_sha256']) for row in rows])
    if (source_hash != report['source_hash'] or source_hash != approval['source_hash']
            or file_sha(audit / 'overlap/review.json') != approval['review_sha256']):
        raise ValueError('The approval and overlap evidence must refer to the current source and review')
    indexes = {row['doc_id']: i for i, row in enumerate(rows)}
    review, _ = candidates_for_review(data, rows)
    revision_links = {key for key, item in review.items() if item['category'] == 'likely near duplicate'}
    equivalents = {}
    for i, row in enumerate(rows):
        equivalents.setdefault(row['normalized_sha256'], []).append(i)
    equality_links = {pair for members in equivalents.values() for pair in combinations(members, 2)}
    links = sorted(equality_links | revision_links)
    accepted = {tuple(indexes[doc_id] for doc_id in record['doc_ids']) for record in report['pairs']
                if record['proposed_duplicate']}
    if (accepted != set(links) or len(links) != approval['accepted_links']
            or len(revision_links - equality_links) != approval['reviewed_revision_links']):
        raise ValueError('The derived normalized-equality and revision links differ from the approved graph')

    groups, group_for, removed, pool, clean_fit, clean_val, test = partition_roles(rows, links, 'normalized_sha256')
    clean_roles = {'train': clean_fit, 'validation': clean_val, 'test': test}
    if (len(removed) != approval['removed_training_records']
            or {role: len(indices) for role, indices in clean_roles.items()} != approval['clean_partition_sizes']):
        raise ValueError('The materialised role sizes differ from the approved counts')
    original_fit, original_val = split_train(list(range(len(supplied['train']))), rows, group_for)
    original_roles = {'train': original_fit, 'validation': original_val, 'test': test}
    group_ids = {key: fingerprint(sorted(rows[i]['doc_id'] for i in members)) for key, members in groups.items()}
    multi_test = {key for key, members in groups.items()
                  if sum(rows[i]['source_split'] == 'test' for i in members) > 1}
    cross_test = {key for key, members in groups.items()
                  if len({rows[i]['source_split'] for i in members}) > 1}
    candidate_pairs = [tuple(indexes[id_] for id_ in pair['doc_ids']) for pair in report['pairs']]
    overlap_sha = fingerprint(report)

    def partition_manifest(protocol, roles):
        assignments = {i: role for role, indices in roles.items() for i in indices}
        group_sets = {role: {group_for[i] for i in indices} for role, indices in roles.items()}
        if len(assignments) != sum(map(len, roles.values())) or group_sets['train'] & group_sets['validation']:
            raise ValueError('Fitting and validation must be disjoint by record and family')
        if protocol == 'clean' and (group_sets['train'] | group_sets['validation']) & group_sets['test']:
            raise ValueError('A duplicate family crosses a clean role')
        crossing = {pair for pair in candidate_pairs
                    if all(i in assignments for i in pair) and assignments[pair[0]] != assignments[pair[1]]}
        documents = {}
        for i, role in sorted(assignments.items()):
            row = rows[i]
            key = group_for[i]
            documents[row['doc_id']] = {
                **{name: row[name] for name in ('filename', 'label', 'language', 'model', 'source_split',
                                                'text_sha256', 'normalized_sha256')},
                'group_id': group_ids[key], 'partition': role, 'test_duplicate_group': key in multi_test,
                'original_cross_test_group': key in cross_test,
            }
        return {
            'schema_version': 2, 'protocol': protocol, 'split_seed': SPLIT_SEED,
            'target_validation_fraction': VALIDATION_FRACTION,
            'actual_validation_fraction': len(roles['validation']) / (len(roles['train']) + len(roles['validation'])),
            'validation_policy': report['preview_method']['validation']['assignment'],
            'source_hash': source_hash, 'audit_fingerprint': overlap_sha,
            'approval_sha256': file_sha(approval_path),
            'partition_ids': {role: [rows[i]['doc_id'] for i in indices] for role, indices in roles.items()},
            'documents': documents,
            'counts': {role: distribution([rows[i] for i in indices]) for role, indices in roles.items()},
            'group_counts': {role: len(keys) for role, keys in group_sets.items()},
            'cross_partition_pairs': {'reported': len(crossing), 'accepted': len(crossing & accepted),
                                      'below_rule': len(crossing - accepted)},
        }

    original = partition_manifest('original', original_roles)
    clean = partition_manifest('clean', clean_roles)
    test_ids = original['partition_ids']['test']
    if test_ids != clean['partition_ids']['test'] or any(
        original['documents'][doc_id] != clean['documents'][doc_id] for doc_id in test_ids
    ):
        raise ValueError('Test identities or family assignments differ across protocols')
    kept = [rows[i] for i in pool]
    # Compare every existing artifact before publishing any changes. A rerun
    # after an interruption can fill in missing outputs without changing roles.
    outputs = {
        representation_path('clean', 'complete', 'train', data): kept,
        representation_path('clean', 'complete', 'test', data): supplied['test'],
        data / 'original/split-manifest.json': original,
        data / 'clean/split-manifest.json': clean,
        audit / 'cleaning-manifest.json': {
            'schema_version': 1, 'approval': approval, 'source_hash': source_hash,
            'audit_fingerprint': overlap_sha, 'individually_reviewed_pairs': len(review),
            'reported_pairs': len(report['pairs']),
            'accepted_equality_pairs': len(equality_links), 'accepted_revision_links': len(revision_links - equality_links),
            'exclusions': [{'doc_id': rows[i]['doc_id'], 'filename': rows[i]['filename'],
                            'group_id': group_ids[group_for[i]], 'reason': reason}
                           for i, reason in sorted(removed.items())],
            'reason_counts': dict(Counter(removed.values())),
            'removed_distribution': distribution([rows[i] for i in sorted(removed)]),
            'training_pool': {'original': distribution(supplied['train']), 'clean': distribution(kept)},
            'validation_membership_overlap': len(set(original['partition_ids']['validation'])
                                                 & set(clean['partition_ids']['validation'])),
            'test_multi_document_families': len(multi_test),
            'remaining_cross_source_pairs': sum(a not in removed and rows[a]['source_split'] != rows[b]['source_split']
                                               for a, b in candidate_pairs),
            'protocol_partitions': {'original': original['counts'], 'clean': clean['counts']},
        },
    }
    for path, content in outputs.items():
        if path.exists() and read_json(path) != content:
            raise ValueError(f'Existing frozen protocol artifact differs: {path}')
    for path, content in outputs.items():
        if not path.exists():
            write_json(path, content)
    return outputs[audit / 'cleaning-manifest.json']
