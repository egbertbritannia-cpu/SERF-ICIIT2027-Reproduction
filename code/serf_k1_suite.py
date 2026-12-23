"""Bounded Kaggle reruns, protocol SERF-K1. IMPLEMENTED_NOT_RUN on research models.

Imported by four generated, self-contained notebooks. No import-time downloads,
training, credentials, manuscript changes, or historical-output writes.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import platform
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split


LABELS = ['A', 'F', 'FT', 'L', 'LF', 'MN', 'O', 'PE', 'PO', 'SC', 'SE', 'US']
RISKY = ['A', 'L', 'FT', 'MN', 'PO', 'SC', 'PE', 'O', 'US']
TRAIN_SEEDS = [42, 123, 2024]
SPLIT_SEEDS = [42, 123, 2024]
MODEL_IDS = {
    'electra': ['google/electra-base-discriminator'],
    'roberta': ['FacebookAI/roberta-base'],
    'bert': ['google-bert/bert-base-uncased'],
    'distilbert': ['distilbert/distilbert-base-uncased'],
    'modernbert': ['answerdotai/ModernBERT-base'],
    'electra_roberta': ['google/electra-base-discriminator', 'FacebookAI/roberta-base'],
    'bert_roberta': ['google-bert/bert-base-uncased', 'FacebookAI/roberta-base'],
    'modernbert_electra': ['answerdotai/ModernBERT-base', 'google/electra-base-discriminator'],
}
SHARDS = {
    1: ['electra', 'electra_roberta'],
    2: ['roberta', 'bert'],
    3: ['distilbert', 'modernbert'],
    4: ['bert_roberta', 'modernbert_electra', 'tfidf_svm'],
}
MODES = ['selector_only', 'always_fusion', 'confidence_only', 'margin_only',
         'risky_class_only', 'no_risky_class', 'full']
DEFAULT = {
    'protocol': 'SERF-K1', 'epochs': 30, 'max_length': 128,
    'batch_size': 4, 'accumulation': 4, 'eval_batch_size': 16,
    'lr': 2e-5, 'weight_decay': 0.01, 'max_grad_norm': 1.0,
    'augmentation': False, 'amp': True, 'random_draws': 200,
    'bootstrap_draws': 2000, 'budget_hours': 3.0, 'max_disk_gb': 16,
    'split_seeds': SPLIT_SEEDS, 'train_seeds': TRAIN_SEEDS,
    'external': None,
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')
    os.replace(tmp, path)


def read_frame(raw, expected_sha):
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError('Dataset SHA256 mismatch')
    f = pd.read_csv(io.BytesIO(raw))
    if not {'ProjectID', 'RequirementText', 'class'} <= set(f):
        raise ValueError('Expected ProjectID, RequirementText, class')
    f['source_row_index'] = np.arange(len(f))
    if f[['ProjectID', 'RequirementText', 'class']].isna().any().any():
        raise ValueError('Missing source values: resolve explicitly; do not silently filter')
    if set(f['class']) != set(LABELS):
        raise ValueError('Unexpected label vocabulary')
    f['label'] = f['class'].map({s: i for i, s in enumerate(LABELS)})
    f['sample_id'] = [expected_sha + ':' + str(i) for i in f.source_row_index]
    f['project'] = f.ProjectID.astype(str)
    return f


def split_frame(frame, kind, seed):
    """Partition raw rows first; normalize texts only afterwards. Never retry seeds."""
    if kind == 'random':
        tr, rest = train_test_split(frame, test_size=.3, stratify=frame.label, random_state=seed)
        va, te = train_test_split(rest, test_size=.5, stratify=rest.label, random_state=seed)
    elif kind == 'project':
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=.15, random_state=seed).split(
            frame, groups=frame.project))
        rest, te = frame.iloc[a], frame.iloc[b]
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=.15 / .85, random_state=seed).split(
            rest, groups=rest.project))
        tr, va = rest.iloc[a], rest.iloc[b]
    else:
        raise ValueError(kind)
    parts = {name: x.copy() for name, x in [('train', tr), ('validation', va), ('test', te)]}
    ids = [set(x.sample_id) for x in parts.values()]
    if any(ids[i] & ids[j] for i in range(3) for j in range(i)):
        raise AssertionError('Overlapping sample IDs')
    if set(parts['train'].label) != set(range(len(LABELS))):
        raise ValueError('BLOCKED: missing training classes in predeclared split; no seed search')
    if kind == 'project':
        groups = [set(x.project) for x in parts.values()]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise AssertionError('Project leakage')
    for x in parts.values():
        x['text'] = x.RequirementText.astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
        if (x.text == '').any():
            raise ValueError('Empty requirement; explicit data decision required')
    manifest = {
        'kind': kind, 'split_seed': seed, 'label_order': LABELS,
        'source_rows': {k: x.source_row_index.astype(int).tolist() for k, x in parts.items()},
        'support': {k: [int((x.label == i).sum()) for i in range(len(LABELS))] for k, x in parts.items()},
        'projects': {k: sorted(set(x.project)) for k, x in parts.items()},
    }
    manifest['fingerprint'] = digest(manifest)
    return parts, manifest


def metrics(y, pred):
    return {
        'accuracy': float(accuracy_score(y, pred)),
        'macro_f1': float(f1_score(y, pred, labels=range(len(LABELS)), average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y, pred, labels=range(len(LABELS)), average='weighted', zero_division=0)),
        'per_class': classification_report(y, pred, labels=range(len(LABELS)), target_names=LABELS,
                                           output_dict=True, zero_division=0),
    }


def masks(probs, tau, delta):
    p = np.asarray(probs, dtype=float)
    if p.ndim != 2 or p.shape[1] != len(LABELS) or not np.isfinite(p).all():
        raise ValueError('Invalid selector probability shape/values')
    if np.any(p < 0) or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError('Invalid probability simplex')
    top = np.sort(p, axis=1)[:, -2:]
    c = top[:, 1] < tau
    m = top[:, 1] - top[:, 0] < delta
    r = np.isin(p.argmax(1), [LABELS.index(x) for x in RISKY])
    return {'selector_only': np.zeros(len(p), bool), 'always_fusion': np.ones(len(p), bool),
            'confidence_only': c, 'margin_only': m, 'risky_class_only': r,
            'no_risky_class': c | m, 'full': c | m | r}


def select_thresholds(y, probs, fusion_pred):
    """Predeclared per-variant validation tuning; preserve fixed full thresholds too."""
    selector = probs.argmax(1)
    selected = {}
    for mode in MODES:
        candidates = []
        for tau in [.70, .80, .85, .90]:
            for delta in [.15, .20]:
                mask = masks(probs, tau, delta)[mode]
                pred = np.where(mask, fusion_pred, selector)
                candidates.append((float(f1_score(y, pred, labels=range(len(LABELS)),
                                                  average='macro', zero_division=0)),
                                   -float(mask.mean()), float(accuracy_score(y, pred)),
                                   -tau, -delta, tau, delta))
        best = max(candidates)
        selected[mode] = {'tau': best[-2], 'delta': best[-1], 'validation_macro_f1': best[0]}
    return selected


def align_predictions(selector, fusion):
    for key in ['protocol_hash', 'split_fingerprint', 'train_seed', 'label_order']:
        if selector['meta'][key] != fusion['meta'][key]:
            raise ValueError('Mismatched ' + key)
    a, b = selector['records'], fusion['records']
    if len({r['sample_id'] for r in a}) != len(a) or len({r['sample_id'] for r in b}) != len(b):
        raise ValueError('Duplicate sample IDs')
    lookup = {r['sample_id']: r for r in b}
    if set(lookup) != {r['sample_id'] for r in a}:
        raise ValueError('Mismatched samples')
    b = [lookup[r['sample_id']] for r in a]
    if any(x['y_true'] != y['y_true'] or x['project'] != y['project'] for x, y in zip(a, b)):
        raise ValueError('Mismatched ground truth/project')
    return a, b


def cluster_ci(y, a, b, groups, draws=2000):
    """Paired project bootstrap conditional on fixed checkpoints and one test split.

    This interval does NOT cover retraining, model selection, or overlapping-split
    uncertainty. No p-value or cross-seed independence assumption is introduced.
    """
    y, a, b, groups = map(np.asarray, (y, a, b, groups))
    unique = np.unique(groups)
    if len(unique) < 2:
        return {'status': 'BLOCKED', 'reason': 'Fewer than two test projects'}
    buckets = [np.flatnonzero(groups == g) for g in unique]
    rng = np.random.default_rng(7729)
    differences, missing = [], 0
    for _ in range(draws):
        idx = np.concatenate([buckets[j] for j in rng.integers(0, len(unique), len(unique))])
        missing += int(len(np.unique(y[idx])) < len(LABELS))
        differences.append(f1_score(y[idx], a[idx], labels=range(len(LABELS)), average='macro', zero_division=0)
                           - f1_score(y[idx], b[idx], labels=range(len(LABELS)), average='macro', zero_division=0))
    return {'status': 'RUN_VERIFIED', 'method': 'paired_project_cluster_percentile_bootstrap',
            'scope': 'conditional on fixed models and this held-out split; not retraining uncertainty',
            'draws': draws, 'test_projects': len(unique), 'draws_missing_classes': missing,
            'difference': float(f1_score(y, a, labels=range(len(LABELS)), average='macro', zero_division=0)
                                - f1_score(y, b, labels=range(len(LABELS)), average='macro', zero_division=0)),
            'ci95': np.quantile(differences, [.025, .975]).tolist()}


def environment():
    import importlib.metadata as md
    result = {'python': platform.python_version(), 'platform': platform.platform()}
    for name in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'torch', 'transformers', 'tokenizers', 'safetensors']:
        try:
            result[name] = md.version(name)
        except md.PackageNotFoundError:
            result[name] = None
    try:
        import torch
        result.update(cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                      gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        pass
    return result


def model_factory(name, revisions, weights):
    import torch
    from torch import nn
    from transformers import AutoModel

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoders = nn.ModuleList([AutoModel.from_pretrained(
                mid, revision=revisions[mid], trust_remote_code=False, attn_implementation='eager')
                for mid in MODEL_IDS[name]])
            for enc in self.encoders:
                layers = getattr(getattr(enc, 'encoder', None), 'layer', None)
                if layers is None:
                    layers = getattr(enc, 'layers', None)
                if layers is None:
                    layers = getattr(getattr(enc, 'transformer', None), 'layer', None)
                if layers is None:
                    raise ValueError('Unknown encoder layer layout')
                # Legacy lower-eight freeze; DistilBERT is a fully fine-tuned cheap baseline.
                count = 0 if name == 'distilbert' else 8
                if count > len(layers):
                    raise ValueError('Freeze count exceeds layer count')
                for layer in layers[:count]:
                    for p in layer.parameters():
                        p.requires_grad = False
            hidden = [e.config.hidden_size for e in self.encoders]
            if name == 'modernbert_electra':
                if hidden[0] != hidden[1]:
                    raise ValueError('Gated fusion requires equal dimensions')
                self.gate = nn.Linear(sum(hidden), hidden[0])
                self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(hidden[0], len(LABELS)))
            elif len(hidden) == 2:
                self.head = nn.Sequential(nn.Dropout(.2), nn.LayerNorm(sum(hidden)),
                                          nn.Linear(sum(hidden), 768), nn.GELU(), nn.Dropout(.2),
                                          nn.Linear(768, len(LABELS)))
            else:
                self.head = nn.Sequential(nn.LayerNorm(hidden[0]), nn.Linear(hidden[0], hidden[0]),
                                          nn.GELU(), nn.Dropout(.2), nn.Linear(hidden[0], len(LABELS)))
            self.register_buffer('class_weights', torch.tensor(weights, dtype=torch.float32))

        def forward(self, inputs):
            hs = [e(**x).last_hidden_state[:, 0, :] for e, x in zip(self.encoders, inputs)]
            if name == 'modernbert_electra':
                g = torch.sigmoid(self.gate(torch.cat(hs, dim=-1)))
                h = g * hs[0] + (1 - g) * hs[1]
            else:
                h = torch.cat(hs, dim=-1) if len(hs) > 1 else hs[0]
            return self.head(h)
    return Classifier()


def trainable_state(model):
    keys = {k for k, p in model.named_parameters() if p.requires_grad}
    keys.update(k for k, _ in model.named_buffers())
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in keys}


def restore_trainable(model, state):
    expected = set(trainable_state(model))
    if set(state) != expected:
        raise ValueError('Checkpoint trainable parameter layout mismatch')
    model.load_state_dict(state, strict=False)  # Frozen tensors restored from pinned HF revision.


def atomic_torch_save(path, value):
    import torch
    tmp = Path(str(path) + '.partial')
    torch.save(value, tmp)
    os.replace(tmp, path)


def tokenize_parts(parts, name, revisions, config):
    import torch
    from transformers import AutoTokenizer
    tokens, reports = {}, {}
    tokenizers = [AutoTokenizer.from_pretrained(mid, revision=revisions[mid], trust_remote_code=False)
                  for mid in MODEL_IDS[name]]
    for split, f in parts.items():
        tokens[split] = [tok(f.text.tolist(), truncation=True, padding='max_length',
                             max_length=config['max_length'], return_tensors='pt',
                             return_token_type_ids=False) for tok in tokenizers]
        reports[split] = []
        for tok in tokenizers:
            lengths = [len(tok.encode(t, truncation=False)) for t in f.text]
            reports[split].append({'max_tokens': max(lengths),
                                   'truncated_rows': sum(n > config['max_length'] for n in lengths)})
    return tokens, reports


def batch_inputs(encoded, indices, device):
    return [{k: v[indices].to(device) for k, v in x.items()} for x in encoded]


def predict(model, encoded, config):
    import torch
    model.eval()
    out = []
    n = len(encoded[0]['input_ids'])
    with torch.inference_mode():
        for start in range(0, n, config['eval_batch_size']):
            inputs = batch_inputs(encoded, slice(start, start + config['eval_batch_size']), 'cuda')
            logits = model(inputs)
            out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def benchmark(model, encoded, config, routed=None):
    """Real encoder execution. Cached tokenized validation inputs; excludes tokenization.

    Comparisons across sessions/hardware require a separate matched replay; every
    record includes hardware/session metadata. SVM CPU timings are kept separate.
    """
    import torch
    models = [model] + ([routed[0]] if routed else [])
    for m in models:
        m.eval()
    n = min(64, len(encoded[0]['input_ids']))

    def call(start, bs):
        x = batch_inputs(encoded, slice(start, min(start + bs, n)), 'cuda')
        if routed is None:
            return model(x)
        fusion, threshold = routed
        logits = model(x[:1])
        p = torch.softmax(logits.float(), -1)
        top = p.topk(2, dim=1).values
        hard = (top[:, 0] < threshold['tau']) | (top[:, 0] - top[:, 1] < threshold['delta'])
        hard |= torch.isin(p.argmax(1), torch.tensor([LABELS.index(s) for s in RISKY], device='cuda'))
        if hard.any():
            logits[hard] = fusion([{k: v[hard] for k, v in row.items()} for row in x])
        return logits

    result = {'status': 'RUN_VERIFIED', 'scope': 'FP32 cached-token validation inputs; H2D included; no tokenization',
              'environment': environment(), 'validation_samples': n}
    with torch.inference_mode():
        for _ in range(10):
            call(0, 1)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for repeat in range(3):
            for i in range(n):
                torch.cuda.synchronize()
                t = time.perf_counter()
                call(i, 1)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t) * 1000)
        result.update(latency_p50_ms=float(np.median(times)), latency_p95_ms=float(np.quantile(times, .95)),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(), repeats=3)
        result['throughput'] = {}
        for bs in [1, 8, 16]:
            call(0, bs)
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(3):
                for i in range(0, n, bs):
                    call(i, bs)
            torch.cuda.synchronize()
            result['throughput'][str(bs)] = 3 * n / (time.perf_counter() - t)
    return result


class BudgetStop(Exception):
    pass


def check_budget(deadline, root, config):
    if time.monotonic() > deadline - 300:
        raise BudgetStop('Session budget: save outputs and continue in a later version')
    size = sum(p.stat().st_size for p in Path(root).rglob('*') if p.is_file())
    if size > config['max_disk_gb'] * 1024**3 or shutil.disk_usage(root).free < 2 * 1024**3:
        raise BudgetStop('Disk budget: preserve outputs and archive before continuing')


def export_predictions(path, f, probabilities, meta):
    records = [{'sample_id': r.sample_id, 'source_row_index': int(r.source_row_index),
                'project': r.project, 'y_true': int(r.label), 'prediction': int(p.argmax()),
                'probabilities': p.astype(float).tolist()}
               for r, p in zip(f.itertuples(), probabilities)]
    write_json(path, {'meta': meta, 'records': records})


def run_neural(job, parts, manifest, root, config, deadline, revisions, protocol_hash):
    import gc
    import torch
    name, seed = job['model'], job['train_seed']
    jobdir = root / job['id']
    jobdir.mkdir(exist_ok=True, parents=True)
    identity = dict(job=job, protocol_hash=protocol_hash, split_fingerprint=manifest['fingerprint'])
    identity_hash = digest(identity)
    marker = jobdir / 'complete.json'
    if marker.exists():
        result = json.loads(marker.read_text())
        if result['identity_hash'] != identity_hash:
            raise ValueError('Completed job identity mismatch')
        for fn, expected in result['files'].items():
            if file_hash(jobdir / fn) != expected:
                raise ValueError('Completed artifact modified: ' + fn)
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    counts = np.bincount(parts['train'].label, minlength=len(LABELS))
    weights = len(parts['train']) / (len(LABELS) * counts)
    model = model_factory(name, revisions, weights).cuda()
    encoded, truncation = tokenize_parts(parts, name, revisions, config)
    write_json(jobdir / 'tokenization.json', truncation)
    write_json(jobdir / 'split.json', manifest)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=config['lr'], weight_decay=config['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', enabled=config['amp'])
    latest, best = jobdir / 'resume.pt', jobdir / 'best.pt'
    first_epoch, best_score, history = 0, -1., []
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=False)
        if state['identity_hash'] != identity_hash:
            raise ValueError('Resume identity mismatch')
        restore_trainable(model, state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        first_epoch, best_score, history = state['epoch'], state['best_score'], state['history']
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        del state
    labels = torch.tensor(parts['train'].label.to_numpy(), device='cuda')
    session_start = time.perf_counter()
    for epoch in range(first_epoch, config['epochs']):
        check_budget(deadline, root, config)
        model.train()
        order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(seed + epoch)).numpy()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        batches = math.ceil(len(order) / config['batch_size'])
        for step, start in enumerate(range(0, len(order), config['batch_size'])):
            if time.monotonic() > deadline - 300:
                raise BudgetStop('Epoch interrupted by time budget; resume from the last complete epoch')
            ix = order[start:start + config['batch_size']]
            x = batch_inputs(encoded['train'], ix, 'cuda')
            # Scale the final partial accumulation window by its actual batch count.
            window_start = (step // config['accumulation']) * config['accumulation']
            window_size = min(config['accumulation'], batches - window_start)
            with torch.autocast('cuda', dtype=torch.float16, enabled=config['amp']):
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits, labels[ix], weight=model.class_weights)
            scaler.scale(loss / window_size).backward()
            losses.append(float(loss.detach()))
            if (step + 1) % config['accumulation'] == 0 or step + 1 == batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['max_grad_norm'])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        vp = predict(model, encoded['validation'], config)
        score = metrics(parts['validation'].label, vp.argmax(1))['macro_f1']
        history.append({'epoch': epoch + 1, 'train_loss': float(np.mean(losses)), 'validation_macro_f1': score})
        if score > best_score:
            best_score = score
            atomic_torch_save(best, {'identity_hash': identity_hash, 'state': trainable_state(model),
                                     'epoch': epoch + 1, 'revisions': revisions})
        atomic_torch_save(latest, {'identity_hash': identity_hash, 'model': trainable_state(model),
                                  'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                                  'epoch': epoch + 1, 'best_score': best_score, 'history': history,
                                  'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                                  'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()})
        write_json(jobdir / 'history.json', history)
        print(job['id'], history[-1], flush=True)
    restore_trainable(model, torch.load(best, map_location='cpu', weights_only=False)['state'])
    meta = {**identity, 'identity_hash': identity_hash, 'protocol_hash': protocol_hash,
            'split_fingerprint': manifest['fingerprint'], 'train_seed': seed, 'label_order': LABELS,
            'checkpoint_sha256': file_hash(best), 'revisions': revisions, 'environment': environment()}
    outputs = ['best.pt', 'history.json', 'split.json', 'tokenization.json']
    for split in ['validation', 'test']:
        probs = predict(model, encoded[split], config)
        export_predictions(jobdir / (split + '.json'), parts[split], probs, meta)
        write_json(jobdir / (split + '_metrics.json'), metrics(parts[split].label, probs.argmax(1)))
        outputs.extend([split + '.json', split + '_metrics.json'])
    write_json(jobdir / 'benchmark.json', benchmark(model, encoded['validation'], config))
    outputs.append('benchmark.json')
    # Release optimizer states by replacing only this new run's resumable file.
    # Historical checkpoints and all completed best.pt files remain untouched.
    write_json(marker, {'status': 'RUN_VERIFIED', 'identity_hash': identity_hash,
                        'training_seconds_this_session': time.perf_counter() - session_start,
                        'files': {fn: file_hash(jobdir / fn) for fn in outputs}})
    atomic_torch_save(latest, {'completed': True, 'identity_hash': identity_hash})
    del model, optimizer, scaler, encoded
    gc.collect()
    torch.cuda.empty_cache()


def run_svm(job, parts, manifest, root, config, protocol_hash):
    import pickle
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC
    d = root / job['id']
    d.mkdir(exist_ok=True, parents=True)
    identity_hash = digest({'job': job, 'protocol_hash': protocol_hash, 'split': manifest['fingerprint']})
    marker = d / 'complete.json'
    if marker.exists():
        done = json.loads(marker.read_text())
        if done['identity_hash'] != identity_hash or any(file_hash(d / fn) != h for fn, h in done['files'].items()):
            raise ValueError('SVM completion mismatch')
        return
    candidates = []
    for c in [.1, 1., 10.]:
        model = Pipeline([('tfidf', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                          ('svm', LinearSVC(C=c, class_weight='balanced', dual=True,
                                            random_state=42, max_iter=10000))])
        model.fit(parts['train'].text, parts['train'].label)
        score = metrics(parts['validation'].label, model.predict(parts['validation'].text))['macro_f1']
        candidates.append((score, -c, model))
    _, neg_c, model = max(candidates, key=lambda x: x[:2])
    with open(d / 'best.pkl', 'wb') as f:
        pickle.dump(model, f)
    write_json(d / 'split.json', manifest)
    meta = {'protocol_hash': protocol_hash, 'split_fingerprint': manifest['fingerprint'],
            'train_seed': 42, 'label_order': LABELS, 'C': -neg_c,
            'checkpoint_sha256': file_hash(d / 'best.pkl'), 'environment': environment()}
    for split in ['validation', 'test']:
        f = parts[split]
        pred = model.predict(f.text)
        records = [{'sample_id': r.sample_id, 'source_row_index': int(r.source_row_index),
                    'project': r.project, 'y_true': int(r.label), 'prediction': int(p)}
                   for r, p in zip(f.itertuples(), pred)]
        write_json(d / (split + '.json'), {'meta': meta, 'records': records})
        write_json(d / (split + '_metrics.json'), metrics(f.label, pred))
    timings = []
    sample = parts['validation'].text.iloc[:64].tolist()
    for text in sample[:10]:
        model.predict([text])
    for _ in range(3):
        for text in sample:
            t = time.perf_counter()
            model.predict([text])
            timings.append((time.perf_counter() - t) * 1000)
    write_json(d / 'benchmark.json', {'status': 'RUN_VERIFIED', 'scope': 'CPU, includes TF-IDF transform',
                                     'environment': environment(), 'p50_ms': float(np.median(timings)),
                                     'p95_ms': float(np.quantile(timings, .95))})
    files = ['best.pkl', 'split.json', 'validation.json', 'test.json', 'validation_metrics.json',
             'test_metrics.json', 'benchmark.json']
    write_json(marker, {'status': 'RUN_VERIFIED', 'identity_hash': identity_hash,
                        'files': {fn: file_hash(d / fn) for fn in files}})


def routing_analysis(root, kind, split_seed, train_seed, parts, config):
    prefix = f'{kind}_{split_seed}'
    sd, fd = root / f'{prefix}_electra_{train_seed}', root / f'{prefix}_electra_roberta_{train_seed}'
    if not (sd / 'complete.json').exists() or not (fd / 'complete.json').exists():
        return
    sv, fv = [json.loads((d / 'validation.json').read_text()) for d in [sd, fd]]
    va, vb = align_predictions(sv, fv)
    selected = select_thresholds(np.array([r['y_true'] for r in va]),
                                 np.array([r['probabilities'] for r in va]),
                                 np.array([r['prediction'] for r in vb]))
    out = root / f'{prefix}_routing_{train_seed}'
    out.mkdir(exist_ok=True)
    write_json(out / 'thresholds_validation_only.json', selected)
    st, ft = [json.loads((d / 'test.json').read_text()) for d in [sd, fd]]
    a, b = align_predictions(st, ft)
    y = np.array([r['y_true'] for r in a])
    p = np.array([r['probabilities'] for r in a])
    ep, fp = p.argmax(1), np.array([r['prediction'] for r in b])
    results, predictions = {}, {}
    for tuning in ['fixed_full_thresholds', 'per_variant_validation_tuned']:
        results[tuning] = {}
        for mode in MODES:
            t = selected['full'] if tuning == 'fixed_full_thresholds' else selected[mode]
            mask = masks(p, t['tau'], t['delta'])[mode]
            pred = np.where(mask, fp, ep)
            predictions[tuning + ':' + mode] = pred.tolist()
            results[tuning][mode] = {**metrics(y, pred), 'route_rate': float(mask.mean()),
                                    'corrected': int(np.sum(mask & (ep != y) & (fp == y))),
                                    'degraded': int(np.sum(mask & (ep == y) & (fp != y)))}
    full_t = selected['full']
    ms = masks(p, full_t['tau'], full_t['delta'])
    patterns = np.stack([ms['confidence_only'], ms['margin_only'], ms['risky_class_only']], axis=1)
    unique, counts = np.unique(patterns, axis=0, return_counts=True)
    overlaps = {''.join(map(str, row.astype(int))): int(n) for row, n in zip(unique, counts)}
    rng = np.random.default_rng(train_seed + 81071)
    random_scores = []
    random_seeds = []
    for _ in range(config['random_draws']):
        draw_seed = int(rng.integers(0, 2**31))
        random_seeds.append(draw_seed)
        idx = np.random.default_rng(draw_seed).choice(len(y), int(ms['full'].sum()), replace=False)
        mask = np.zeros(len(y), bool)
        mask[idx] = True
        random_scores.append(metrics(y, np.where(mask, fp, ep))['macro_f1'])
    write_json(out / 'results.json', {'status': 'RUN_VERIFIED', 'results': results, 'trigger_overlap': overlaps,
                                     'random_draw_seeds': random_seeds, 'random_macro_f1': random_scores,
                                     'random_scope': 'routing-randomness distribution; not a performance CI',
                                     'source_checkpoints': [st['meta']['checkpoint_sha256'], ft['meta']['checkpoint_sha256']]})
    full_pred = np.array(predictions['fixed_full_thresholds:full'])
    comparisons = {}
    for mode in ['selector_only', 'always_fusion', 'risky_class_only']:
        baseline = np.array(predictions['fixed_full_thresholds:' + mode])
        comparisons[mode] = cluster_ci(y, full_pred, baseline, [r['project'] for r in a],
                                       draws=config['bootstrap_draws'])
    write_json(out / 'paired_conditional_ci.json', comparisons)
    text_lookup = dict(zip(parts['test'].sample_id, parts['test'].text))
    rows = []
    for i, r in enumerate(a):
        rows.append({'sample_id': r['sample_id'], 'project': r['project'], 'text': text_lookup[r['sample_id']],
                     'true_label': LABELS[y[i]], 'selector': LABELS[ep[i]], 'fusion': LABELS[fp[i]],
                     'full': LABELS[full_pred[i]], 'routed': bool(ms['full'][i]),
                     'confidence_trigger': bool(ms['confidence_only'][i]), 'margin_trigger': bool(ms['margin_only'][i]),
                     'class_trigger': bool(ms['risky_class_only'][i]),
                     'manual_error_category': '', 'manual_mixed_FR_NFR': ''})
    pd.DataFrame(rows).to_csv(out / 'error_review.csv', index=False)
    write_json(out / 'predictions_by_variant.json', {'sample_ids': [r['sample_id'] for r in a],
                                                   'predictions': predictions})


def routed_benchmark(root, job, parts, manifest, config, revisions, protocol_hash):
    import gc
    import torch
    kind, split_seed, seed = job['kind'], job['split_seed'], job['train_seed']
    prefix = f'{kind}_{split_seed}'
    sd, fd = root / f'{prefix}_electra_{seed}', root / f'{prefix}_electra_roberta_{seed}'
    out = root / f'{prefix}_routing_{seed}'
    if not (out / 'thresholds_validation_only.json').exists() or (out / 'matched_benchmark.json').exists():
        return
    counts = np.bincount(parts['train'].label, minlength=len(LABELS))
    weights = len(parts['train']) / (len(LABELS) * counts)
    e, f = [model_factory(name, revisions, weights).cuda() for name in ['electra', 'electra_roberta']]
    for model, d in [(e, sd), (f, fd)]:
        restore_trainable(model, torch.load(d / 'best.pt', map_location='cpu', weights_only=False)['state'])
    enc, _ = tokenize_parts({'validation': parts['validation']}, 'electra_roberta', revisions, config)
    x = enc['validation']
    t = json.loads((out / 'thresholds_validation_only.json').read_text())['full']
    # Keep identical resident models for the direct three-way timing; report that footprint explicitly.
    result = {'selector_only': benchmark(e, x[:1], config), 'static_fusion': benchmark(f, x, config),
              'serf_full': benchmark(e, x, config, routed=(f, t)),
              'memory_scope': 'both selector and fusion resident for all three; standalone memory in job benchmarks',
              'protocol_hash': protocol_hash, 'split_fingerprint': manifest['fingerprint']}
    write_json(out / 'matched_benchmark.json', result)
    del e, f, enc
    gc.collect()
    torch.cuda.empty_cache()


def make_jobs(shard, config):
    jobs = []
    for kind in ['random', 'project']:
        for split_seed in config['split_seeds']:
            for seed in config['train_seeds']:
                for model in SHARDS[shard]:
                    if model == 'tfidf_svm' and seed != config['train_seeds'][0]:
                        continue  # No identical three-fold replication of a deterministic SVM fit.
                    jobs.append({'kind': kind, 'split_seed': split_seed, 'train_seed': seed,
                                 'model': model, 'id': f'{kind}_{split_seed}_{model}_{seed}'})
    return jobs


def aggregate_outputs(roots, output, draws=2000):
    """Read only verified outputs; never pool overlapping holdouts as independent.

    Attach the four private notebook outputs as Kaggle inputs, then call this
    function in any shard. Absent model/seed combinations remain missing.
    """
    roots = [Path(p) for p in roots]
    protocols = [json.loads((p / 'protocol.json').read_text()) for p in roots]
    if len({digest(p) for p in protocols}) != 1:
        raise ValueError('Cannot combine different protocols')
    rows, cache, route = [], {}, {}
    for root in roots:
        for marker in root.glob('*/complete.json'):
            d = marker.parent
            completed = json.loads(marker.read_text())
            for fn, checksum in completed['files'].items():
                if file_hash(d / fn) != checksum:
                    raise ValueError('Corrupt output: ' + str(d / fn))
            meta = json.loads((d / 'test.json').read_text())
            split = json.loads((d / 'split.json').read_text())
            model = d.name.split(f"{split['kind']}_{split['split_seed']}_", 1)[1].rsplit('_', 1)[0]
            key = (split['kind'], split['split_seed'], meta['meta']['train_seed'], model)
            if key in cache:
                if digest(meta) != digest(cache[key]):
                    raise ValueError('Conflicting duplicate results')
                continue
            cache[key] = meta
            score = json.loads((d / 'test_metrics.json').read_text())
            rows.append({'kind': key[0], 'split_seed': key[1], 'train_seed': key[2],
                         'model': model, 'macro_f1': score['macro_f1'], 'accuracy': score['accuracy'],
                         'weighted_f1': score['weighted_f1'], 'checkpoint': meta['meta']['checkpoint_sha256']})
        for f in root.glob('*_routing_*/predictions_by_variant.json'):
            stem = f.parent.name.split('_')
            key = (stem[0], int(stem[1]), int(stem[-1]))
            route[key] = json.loads(f.read_text())
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(rows)
    if scores.empty:
        write_json(out / 'aggregate.json', {'status': 'BLOCKED', 'reason': 'No verified completed jobs'})
        return
    scores.to_csv(out / 'individual_runs.csv', index=False)
    # Between-seed SD for each split, and between-split descriptive variation are separate.
    summary = scores.groupby(['kind', 'split_seed', 'model']).macro_f1.agg(['mean', 'std', 'count'])
    summary.to_csv(out / 'per_split_seed_summary.csv')
    split_means = summary['mean'].reset_index()
    split_means.groupby(['kind', 'model'])['mean'].agg(['mean', 'std', 'count']).to_csv(
        out / 'between_split_descriptive_summary.csv')
    paired = {}
    for key, routed in route.items():
        selector = cache.get((*key, 'electra'))
        if selector is None:
            continue
        ids = routed['sample_ids']
        full = np.array(routed['predictions']['fixed_full_thresholds:full'])
        for model in ['electra', 'roberta', 'bert', 'distilbert', 'modernbert',
                      'electra_roberta', 'bert_roberta', 'modernbert_electra', 'tfidf_svm']:
            baseline = cache.get((*key, model))
            if baseline is None:
                continue
            a, b = align_predictions(selector, baseline)
            if [r['sample_id'] for r in a] != ids:
                raise ValueError('Routing output sample order mismatch')
            paired[str((*key, model))] = cluster_ci([r['y_true'] for r in a], full,
                                                   [r['prediction'] for r in b],
                                                   [r['project'] for r in a], draws)
    write_json(out / 'paired_conditional_ci.json', paired)
    write_json(out / 'aggregate.json', {'status': 'PARTIAL' if len(rows) < 150 else 'RUN_VERIFIED',
                                       'verified_model_jobs': len(rows), 'planned_model_jobs': 150,
                                       'external': 'BLOCKED',
                                       'scope': 'descriptive repeated holdouts; no independent-fold p-value'})


def run_suite(shard, raw, dataset_sha, revisions, config=None, output='/kaggle/working/serf-k1', resume=None):
    import torch
    config = {**DEFAULT, **(config or {})}
    if config['external'] is not None:
        raise ValueError('External evaluation BLOCKED pending source/license/dedup/label-map approval')
    if not torch.cuda.is_available():
        raise RuntimeError('GPU unavailable: no automatic CPU fallback for transformer training')
    if any(len(revisions.get(mid, '')) != 40 for ids in MODEL_IDS.values() for mid in ids):
        raise ValueError('All pretrained model revisions must be frozen commit SHAs')
    frame = read_frame(raw, dataset_sha)
    semantic = {k: v for k, v in config.items() if k not in ['budget_hours', 'max_disk_gb']}
    versions = environment()
    version_lock = {k: versions[k] for k in ['python', 'numpy', 'pandas', 'scipy', 'scikit-learn',
                                            'torch', 'transformers', 'tokenizers', 'safetensors']}
    protocol = {'config': semantic, 'dataset_sha256': dataset_sha, 'revisions': revisions,
                'labels': LABELS, 'risky_labels': RISKY, 'models': MODEL_IDS,
                'runtime_versions': version_lock,
                'runner_sha256': file_hash(__file__), 'source_status': 'NEW_MATCHED_RERUN_NOT_LEGACY_REPRODUCTION'}
    ph = digest(protocol)
    root = Path(output) / ph[:16] / f'shard{shard}'
    root.mkdir(parents=True, exist_ok=True)
    if resume:
        source = Path(resume)
        saved = json.loads((source / 'protocol.json').read_text())
        if digest(saved) != ph:
            raise ValueError('Resume protocol mismatch')
        shutil.copytree(source, root, dirs_exist_ok=True)
    write_json(root / 'protocol.json', protocol)
    write_json(root / 'environment.json', environment())
    write_json(root / 'external_blocker.json', {'status': 'BLOCKED', 'task': 'P19/P20',
                                               'reason': 'No approved independent external dataset / label mapping'})
    jobs = make_jobs(shard, config)
    write_json(root / 'jobs.json', {'status': 'PLANNED', 'jobs': jobs})
    deadline = time.monotonic() + 3600 * config['budget_hours']
    for job in jobs:
        try:
            check_budget(deadline, root, config)
            parts, manifest = split_frame(frame, job['kind'], job['split_seed'])
        except BudgetStop as e:
            write_json(root / 'session.json', {'status': 'PARTIAL_BUDGET_STOP', 'reason': str(e),
                                              'next_job': job['id'], 'complete_experiment': False})
            print(str(e), flush=True)
            return root
        except ValueError as e:
            write_json(root / (job['id'] + '_blocked.json'), {'status': 'BLOCKED', 'reason': str(e)})
            continue
        try:
            if job['model'] == 'tfidf_svm':
                run_svm(job, parts, manifest, root, config, ph)
            else:
                run_neural(job, parts, manifest, root, config, deadline, revisions, ph)
            if shard == 1:
                routing_analysis(root, job['kind'], job['split_seed'], job['train_seed'], parts, config)
                check_budget(deadline, root, config)
                routed_benchmark(root, job, parts, manifest, config, revisions, ph)
        except BudgetStop as e:
            write_json(root / 'session.json', {'status': 'PARTIAL_BUDGET_STOP', 'reason': str(e),
                                              'next_job': job['id'], 'complete_experiment': False})
            return root
        except Exception as e:
            write_json(root / 'session.json', {'status': 'FAILED', 'job': job['id'],
                                              'error_type': type(e).__name__, 'reason': str(e),
                                              'complete_experiment': False})
            raise
    complete = sum((root / j['id'] / 'complete.json').exists() for j in jobs)
    write_json(root / 'session.json', {'status': 'RUN_VERIFIED' if complete == len(jobs) else 'PARTIAL_BLOCKED',
                                      'completed_jobs': complete, 'planned_jobs': len(jobs),
                                      'external_status': 'BLOCKED', 'complete_experiment': False})
    return root
