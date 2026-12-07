"""Three-role transfer test using public postings from a separate collection."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort
import tokenizers
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from tokenizers import Tokenizer

from run_experiment import DESCRIPTION_SIMILARITY, SEED, clean, cleaned_skills, fetch_url, normalize, prepare_dataset
from run_validation import MODELS, cross_validate, fit_comparators, predictions

DATASET_URL = "https://data.mendeley.com/public-files/datasets/btf562prk5/files/3d6d1dcf-f73f-4e3e-96c8-3af8e29e45c8"
DATASET_HASH = "a82a602b361aa6ee9cde5632512a4976d094f38876f6f9394447f32a162be45a"
EXTRACTOR_REVISION = "d753904f17c729b9acab16284997afb4017ce3f0"
EXTRACTOR_URL = f"https://huggingface.co/srish327/deberta-v3-skillspan-crf/resolve/{EXTRACTOR_REVISION}"
MODEL_ASSETS = {
    "tokenizer.json": ("tokenizer.json", "40b244adff13af033491ed93e56c53ecfc9c652cde898ac62c09eebcad940f34"),
    "skillex_crf.json": ("skillex_crf.json", "d2f964f21a0ee6b7f06ab524f2e116b598944495d85a9a5f6d8e8107144a1d13"),
    "model_quantized.onnx": ("onnx/model_quantized.onnx", "09fe03b75587f15a81f49911fd1ab41cef0cc56869e7f4aa8e5df1f9f1db67cd"),
}
ROLE_MAP = {"Cybersecurity": "Cybersecurity", "Data Analytics": "Data analysis", "Data Science": "Data science / ML"}
CLASSES = list(ROLE_MAP.values())
SAMPLE_PER_ROLE = 100
MINIMUM_DESCRIPTION = 400
MAX_LENGTH = 512
STRIDE = 32
BATCH_SIZE = 16
CPU_THREADS = 4
WORD = re.compile(r"\w+(?:['’.\-]\w+)*|\S")


def sample_external(path, training):
    source = pd.read_csv(path)
    eligible = source.loc[source["label"].isin(ROLE_MAP)].copy()
    eligible["dataset_row"] = eligible.index + 1
    eligible["role"] = eligible["label"].map(ROLE_MAP)
    eligible["description"] = eligible["jobdescription"].fillna("").str.strip()
    eligible = eligible.loc[eligible["description"].str.len() >= MINIMUM_DESCRIPTION].copy()
    raw_eligible_count = len(eligible)
    eligible["description_key"] = eligible["description"].map(clean)
    eligible = eligible.loc[eligible.groupby("description_key")["role"].transform("nunique") == 1]
    eligible = eligible.drop_duplicates("description_key").reset_index(drop=True)

    # Screen against all six source families, including the three unused in training.
    vectorizer = TfidfVectorizer(ngram_range=(2, 3), min_df=2, dtype=np.float32)
    doc_vectors = vectorizer.fit_transform(pd.concat([training["description"], eligible["description"]]))
    train_count = len(training)
    train_vectors = doc_vectors[:train_count]
    extern_vectors = doc_vectors[train_count:]
    overlapping = set()
    parents = list(range(len(eligible)))

    def root(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for first in range(0, len(eligible), 96):
        batch = extern_vectors[first:first + 96]
        across = (batch @ train_vectors.T).tocoo()
        overlapping.update(across.row[across.data >= DESCRIPTION_SIMILARITY] + first)
        within = (batch @ extern_vectors.T).tocoo()
        linked = (within.data >= DESCRIPTION_SIMILARITY) & (within.col > within.row + first)
        for i, j in zip(within.row[linked] + first, within.col[linked]):
            parents[root(j)] = root(i)

    keep = []
    by_group = eligible.assign(group=[root(i) for i in range(len(eligible))]).groupby("group")
    for _, group in by_group:
        if group["role"].nunique() == 1 and not overlapping.intersection(group.index):
            keep.append(group["dataset_row"].idxmin())
    screened = eligible.loc[keep].copy()
    rng = np.random.default_rng(SEED)
    sampled = [rng.choice(screened.loc[screened["role"].eq(role)].index, size=SAMPLE_PER_ROLE, replace=False)
               for role in CLASSES]
    selected = screened.loc[np.concatenate(sampled)].sort_values("dataset_row").reset_index(drop=True)
    info = {"source_rows": len(source), "role_and_length_eligible": raw_eligible_count,
            "near_duplicates_against_internal": len(overlapping),
            "eligible_after_screening": {str(k): int(v) for k, v in screened["role"].value_counts().items()},
            "sampled_per_role": SAMPLE_PER_ROLE}
    return selected, info


def sentence_spans(text):
    marks = []
    previous_end = 0
    for word in WORD.finditer(text):
        if marks and "\n" in text[previous_end:word.start()]:
            yield marks
            marks = []
        marks.append(word.span())
        previous_end = word.end()
        if word.group() in {".", "!", "?"}:
            yield marks
            marks = []
    if marks:
        yield marks


def bio_tags(scores, trans, initial):
    values = initial + scores[0]
    predecessors = np.empty((len(scores), 3), dtype=np.int8)
    for i in range(1, len(scores)):
        steps = values[:, None] + trans
        predecessors[i] = np.argmax(steps, axis=0)
        values = steps.max(axis=0) + scores[i]
    tags = np.empty(len(scores), dtype=np.int8)
    tags[-1] = np.argmax(values)
    for i in range(len(scores) - 1, 0, -1):
        tags[i - 1] = predecessors[i, tags[i]]
    return tags


def decoded_spans(text, offsets, scores, crfs):
    for index, label in enumerate(("SKILL", "KNOWLEDGE")):
        transition, initial = crfs[index]
        tags = bio_tags(scores[:, index * 3:index * 3 + 3], transition, initial)
        first = None
        for i, tag in enumerate((*tags, 0)):
            if first is not None and tag != 2:
                span = text[offsets[first][0]: offsets[i - 1][1]].strip()
                words = len(span.split())
                if (2 if label == "SKILL" else 1) <= words <= 10:
                    yield {"type": label, "text": span}
                first = None
            if tag == 1:
                first = i


def extract(texts, model_files):
    tokenizer = Tokenizer.from_file(str(model_files["tokenizer.json"]))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=MAX_LENGTH, stride=STRIDE)
    sessions = ort.SessionOptions()
    sessions.intra_op_num_threads = CPU_THREADS
    sessions.inter_op_num_threads = 1
    engine = ort.InferenceSession(str(model_files["model_quantized.onnx"]), sess_options=sessions,
                                  providers=["CPUExecutionProvider"])
    with model_files["skillex_crf.json"].open(encoding="utf-8") as handle:
        crfs = [(np.array(c["transitions"], np.float32), np.array(c["start"], np.float32))
                for c in json.load(handle)]

    segmented = [(i, offsets) for i, text in enumerate(texts) for offsets in sentence_spans(text)]
    jobs = []
    for sentence_id, (posting, offsets) in enumerate(segmented):
        words = [texts[posting][a:b] for a, b in offsets]
        encoded = tokenizer.encode(words, is_pretokenized=True)
        for window_id, encoding in enumerate([encoded, *encoded.overflowing]):
            jobs.append((len(encoding.ids), sentence_id, window_id, encoding))
    jobs.sort(key=lambda row: row[:3])
    first_word_logits = defaultdict(dict)
    print(f"Extracting skills from {len(texts)} postings in {len(jobs)} sentence windows", flush=True)
    for start in range(0, len(jobs), BATCH_SIZE):
        batch = jobs[start:start + BATCH_SIZE]
        ids = np.zeros((len(batch), batch[-1][0]), dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, (length, _, _, x) in enumerate(batch):
            ids[i, :length] = x.ids
            mask[i, :length] = 1
        logits = engine.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        for i, (_, sentence_id, window_id, x) in enumerate(batch):
            interior = [(p, w) for p, w in enumerate(x.word_ids) if w is not None]
            known = first_word_logits[sentence_id]
            for rank, (p, word_id) in enumerate(interior):
                if x.word_ids[p - 1] == word_id:
                    continue
                rank_key = (min(rank, len(interior) - 1 - rank), -window_id)
                if word_id not in known or rank_key > known[word_id][0]:
                    known[word_id] = (rank_key, logits[i, p].copy())
        if (start // BATCH_SIZE) % 64 == 63:
            print(f"Processed {start+len(batch)}/{len(jobs)} windows", flush=True)

    postings = [[] for _ in texts]
    for sentence_id, (posting, offsets) in enumerate(segmented):
        known = first_word_logits[sentence_id]
        if known:
            order = sorted(known)
            scores = np.stack([known[word_id][1] for word_id in order])
            postings[posting].extend(decoded_spans(texts[posting], [offsets[i] for i in order], scores, crfs))
    return postings


def scores(expected, predicted):
    precision, recall, f1, support = precision_recall_fscore_support(
        expected, predicted, labels=CLASSES, average=None, zero_division=0
    )
    return {
        "accuracy": float(np.mean(expected == predicted)), "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()), "macro_f1": float(f1.mean()),
        "correct": int(np.sum(expected == predicted)),
        "per_role": {c: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                         "support": int(support[i])} for i, c in enumerate(CLASSES)},
        "confusion_matrix": confusion_matrix(expected, predicted, labels=CLASSES).tolist(),
    }


def run(internal_dir, external_dir, extractor_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    all_train, _ = prepare_dataset(internal_dir)
    external_path = fetch_url(external_dir, "combined.csv", f"{DATASET_URL}/file_downloaded", DATASET_HASH)
    external, sample_info = sample_external(external_path, all_train)
    files = {name: fetch_url(extractor_dir, name, f"{EXTRACTOR_URL}/{remote}", digest)
             for name, (remote, digest) in MODEL_ASSETS.items()}
    training = all_train.loc[all_train["role"].isin(CLASSES)].reset_index(drop=True)
    internal, _, _ = cross_validate(training, SEED)
    models = fit_comparators(training)
    parsed = extract(external["description"].tolist(), files)
    external["raw"] = [cleaned_skills(spans) for spans in parsed]
    external["normalized"] = external["raw"].map(normalize)
    estimated = predictions(models, external)
    external_scores = {model: scores(external["role"].to_numpy(), estimated[model]) for model in MODELS}
    comparable = {model: scores(training["role"].to_numpy(), internal[model]) for model in MODELS}
    audit = {"dataset_sha256": DATASET_HASH, "extractor_revision": EXTRACTOR_REVISION,
             "extractor_asset_checksums": {name: digest for name, (_, digest) in MODEL_ASSETS.items()},
             "classes": CLASSES, **sample_info, "test_rows": len(external),
             "empty_skill_lists": int((~external["raw"].map(bool)).sum()),
             "internal_postings_for_three_roles": len(training),
             "internal_postings_per_role": {str(k): int(v) for k, v in training["role"].value_counts().items()},
             "internal_three_role_oof": comparable, "external": external_scores,
             "versions": {"onnxruntime": ort.__version__, "tokenizers": tokenizers.__version__}}
    (output/"external_results.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame({"dataset_row": external["dataset_row"], "target": external["role"],
                  "skill_spans_retained": external["raw"].map(len), **estimated}).to_csv(
        output/"external_predictions.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--external-data", type=Path, default=Path("external_data"))
    parser.add_argument("--extractor", type=Path, default=Path("extractor"))
    parser.add_argument("--output", type=Path, default=Path("external_results"))
    args = parser.parse_args()
    run(args.data, args.external_data, args.extractor, args.output)
