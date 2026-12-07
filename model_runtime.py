"""Inference/training layer using the EXACT preprocessing and models of the paper.

The published cross-validation scores are read from `evidence/` and never computed
from the final model's training examples. First launch downloads pinned source
files, checks SHA-256 and trains a six-class classifier on 1,539 postings.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any

import joblib
import numpy as np
import sklearn

from research_pipeline.run_experiment import (
    FILES,
    REVISION,
    ROLE_CUES,
    ROLE_NAMES,
    TOKEN,
    clean,
    fit_models,
    normalize,
    prepare_dataset,
)

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get('SKILL_ROLE_DATA_DIR', ROOT / '.cache' / 'data'))
MODELS = Path(os.environ.get('SKILL_ROLE_MODEL_DIR', ROOT / '.cache' / 'models'))
WEIGHTS = MODELS / 'full_data_models.joblib'
METADATA = MODELS / 'training_metadata.json'
EXPECTED_ROWS = 1539


def parse_skills(raw_text: str) -> tuple[str, ...]:
    """Turn comma/semicolon/newline-separated user skills into paper-style phrases.

    Original training pipeline removes explicit job-role words from skill spans
    to avoid leaking the target. This input parser applies the same rule.
    """
    phrases: set[str] = set()
    for raw_phrase in re.split(r'[,;\n]+', raw_text):
        for piece in ROLE_CUES.split(clean(raw_phrase)):
            piece = piece.strip(' ,.-:;/')
            if piece and TOKEN.search(piece):
                phrases.add(piece)
    return tuple(sorted(phrases))


def _valid_metadata() -> bool:
    if not WEIGHTS.is_file() or not METADATA.is_file():
        return False
    try:
        metadata = json.loads(METADATA.read_text(encoding='utf-8'))
        return (
            metadata['dataset_revision'] == REVISION
            and metadata['source_checksums'] == FILES
            and metadata['training_rows'] == EXPECTED_ROWS
            and metadata['scikit_learn_version'] == sklearn.__version__
            and metadata['role_labels'] == ROLE_NAMES
        )
    except (ValueError, KeyError, OSError, TypeError):
        return False


def train_or_load(*, force: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read only locally generated pickle files; otherwise train on pinned data.

    The pickle is NOT downloaded from the Internet: it is produced by this
    project's own training script. Never commit/accept unknown model pickles.
    """
    if not force and _valid_metadata():
        return joblib.load(WEIGHTS), json.loads(METADATA.read_text(encoding='utf-8'))

    rows, provenance = prepare_dataset(DATA)
    if len(rows) != EXPECTED_ROWS or set(rows['role']) != set(ROLE_NAMES):
        raise ValueError(
            f'Pinned data mismatch: expected {EXPECTED_ROWS} examples for all six roles, '
            f'got {len(rows)}. Training halted; refusing to silently change the study.'
        )

    classifiers = fit_models(rows)
    for kind in ('raw', 'normalized'):
        actual = list(classifiers[kind].classes_)
        if actual != sorted(ROLE_NAMES):
            raise ValueError(f'Unexpected classes for {kind}: {actual}')

    metadata: dict[str, Any] = {
        'dataset_revision': REVISION,
        'source_checksums': FILES,
        'training_rows': int(len(rows)),
        'role_labels': ROLE_NAMES,
        'role_counts': {label: int((rows['role'] == label).sum()) for label in ROLE_NAMES},
        'scikit_learn_version': sklearn.__version__,
        'models': ['raw', 'normalized'],
        'provenance': provenance,
        'model_description': 'TF-IDF with custom token/bigram analyzer + balanced Logistic Regression',
        'evaluation_note': 'The 7-fold scores in evidence/ were measured with held-out employers; this fitted final model uses all 1,539 rows.'
    }

    MODELS.mkdir(parents=True, exist_ok=True)
    temp_weights = WEIGHTS.with_suffix('.tmp')
    temp_meta = METADATA.with_suffix('.tmp')
    try:
        joblib.dump(classifiers, temp_weights, compress=3)
        temp_meta.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temp_weights.replace(WEIGHTS)
        temp_meta.replace(METADATA)
    finally:
        temp_weights.unlink(missing_ok=True)
        temp_meta.unlink(missing_ok=True)
    return classifiers, metadata


def predict_roles(models: dict[str, Any], typed_skills: str, model_name: str = 'raw') -> dict[str, Any]:
    """Predict from skill text using a learned model. No keywords/label rules."""
    if model_name not in ('raw', 'normalized'):
        raise ValueError('Choose raw or normalized model.')
    original = parse_skills(typed_skills)
    if len(original) < 2:
        raise ValueError('Enter at least two technical skills, separated by commas or new lines.')
    parsed = normalize(original) if model_name == 'normalized' else original
    pipeline = models[model_name]
    vectorizer = pipeline.named_steps['tfidfvectorizer']
    classifier = pipeline.named_steps['logisticregression']
    vector = vectorizer.transform([parsed])
    if vector.nnz == 0:
        raise ValueError('None of these skills was found in the training vocabulary. Try skills such as Python, SQL or Docker.')
    scores = classifier.predict_proba(vector)[0]
    ranking = sorted(
        ((str(name), float(score)) for name, score in zip(classifier.classes_, scores)),
        key=lambda pair: pair[1], reverse=True,
    )
    top_label = ranking[0][0]
    target_idx = int(np.flatnonzero(classifier.classes_ == top_label)[0])
    feature_names = vectorizer.get_feature_names_out()
    contributions = sorted(
        ((str(feature_names[term]), float(value * classifier.coef_[target_idx, term]))
         for term, value in zip(vector.indices, vector.data)
         if value * classifier.coef_[target_idx, term] > 0),
        key=lambda pair: pair[1], reverse=True,
    )
    return {
        'role': top_label,
        'ranking': ranking,
        'parsed_skills': parsed,
        'input_skills': original,
        'matched_features': int(vector.nnz),
        'feature_contributions': contributions[:6],
        'model': model_name,
    }


def read_paper_evidence() -> dict[str, Any]:
    return json.loads((ROOT / 'evidence' / 'validation_results.json').read_text(encoding='utf-8'))
