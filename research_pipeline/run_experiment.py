"""Download the pinned public data and reproduce the six-role experiment."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline


REVISION = "e15eb6d87ca62c3fd12379b9e52c388cf001adee"
SOURCE = f"https://huggingface.co/datasets/srish327/tech-jobs-index/resolve/{REVISION}/v1"
FILES = {
    "jobs.parquet": "fdc24982b3ba488492c1b35201a6b7e9709290763b0744b8947d04083834569a",
    "skills.json": "18d9367ef0b0026436beef617c06082590736b2b9f9f27652baa98e0da6739c2",
}
SEED = 42
FOLDS = 7
BOOTSTRAPS = 2000
DESCRIPTION_SIMILARITY = 0.90

ROLE_RULES = {
    "Backend development": r"\bback[ -]?end\b",
    "Cybersecurity": r"\b(?:cyber[ -]?security|information security|infosec|appsec|(?:application|product|cloud|network) security|security (?:engineer|analyst|architect|specialist|consultant)|soc analyst)\b",
    "Data analysis": r"\b(?:data|analytics|business intelligence|bi) analyst\b",
    "Data science / ML": r"\b(?:data scien(?:tist|ce)|(?:machine learning|ml|ai) (?:engineer|scientist))\b",
    "DevOps / cloud": r"\b(?:dev[ -]?ops|sre|site reliability|cloud engineer)\b",
    "Frontend development": r"\bfront[ -]?end\b",
}
ROLE_NAMES = list(ROLE_RULES)
ROLE_ABBREVIATIONS = ["Backend", "Cybersecurity", "Data analysis", "Data science / ML", "DevOps / cloud", "Frontend"]
EXCLUDED_TITLE = re.compile(
    r"\b(?:retail|cashier|store|physical security|asset protection|loss prevention|full[ -]?stack|"
    r"intern|internship|director|vice president|adjunct|instructor|faculty|recruiter|manager|sales)\b"
)
ROLE_PATTERNS = {name: re.compile(pattern) for name, pattern in ROLE_RULES.items()}
ROLE_CUES = re.compile("|".join(f"(?:{pattern})" for pattern in ROLE_RULES.values()))
COMPANY_SUFFIX = re.compile(r"\s+(?:incorporated|inc|llc|ltd|limited|corporation|corp|plc)$")

ALIASES = {
    "amazon web services": ("aws", "aws cloud"),
    "active directory": ("microsoft active directory", "ms active directory"),
    "continuous integration and continuous delivery": ("ci/cd", "ci cd", "ci-cd", "continuous integration/continuous delivery"),
    "endpoint detection and response": ("edr",),
    "google cloud platform": ("gcp", "google cloud"),
    "identity and access management": ("iam",),
    "javascript": ("java script", "js"),
    "jupyter notebook": ("jupyter notebooks",),
    "kubernetes": ("k8s",),
    "microsoft azure": ("ms azure", "azure"),
    "microsoft excel": ("ms excel", "excel"),
    "microsoft power bi": ("ms power bi", "power bi", "powerbi"),
    "microsoft sql server": ("ms sql server", "mssql", "mssql server"),
    "node.js": ("nodejs", "node js"),
    "postgresql": ("postgres",),
    "react.js": ("reactjs", "react js"),
    "rest api": ("restful api", "rest apis", "restful apis"),
    "security information and event management": ("siem",),
    "transact-sql": ("t-sql", "tsql"),
    "virtual private network": ("vpn",),
}
CANONICAL = {term: canonical for canonical, variants in ALIASES.items() for term in (canonical, *variants)}
VARIANT_PATTERN = re.compile(
    r"(?<![\w.-])(?:"
    + "|".join(map(re.escape, sorted(CANONICAL, key=lambda term: (-len(term), term))))
    + r")(?!\w|[.-]\w)"
)
TOKEN = re.compile(r"\b[a-z0-9][a-z0-9_+#]*(?:\.[a-z][a-z0-9_+#]*)*")


def clean(value):
    return " ".join(value.casefold().split())


def role_from_title(title):
    if not isinstance(title, str):
        return None
    title = clean(title)
    if EXCLUDED_TITLE.search(title):
        return None
    matches = [name for name, pattern in ROLE_PATTERNS.items() if pattern.search(title)]
    return matches[0] if len(matches) == 1 else None


def company_key(company):
    if not isinstance(company, str):
        return ""
    key = re.sub(r"[^a-z0-9]+", " ", clean(company)).strip()
    return COMPANY_SUFFIX.sub("", key)


def cleaned_skills(spans):
    phrases = set()
    for span in spans:
        if span.get("type") in {"SKILL", "KNOWLEDGE"}:
            for segment in ROLE_CUES.split(clean(span["text"])):
                segment = segment.strip(" ,.-:;/")
                if TOKEN.search(segment):
                    phrases.add(segment)
    return tuple(sorted(phrases))


def normalize(phrases):
    return tuple(sorted({VARIANT_PATTERN.sub(lambda m: CANONICAL[m[0]], text) for text in phrases}))


def perturb(phrases):
    def swap(match):
        term = match[0]
        canonical = CANONICAL[term]
        return ALIASES[canonical][0] if term == canonical else canonical
    edited = set()
    for phrase in phrases:
        candidate = VARIANT_PATTERN.sub(swap, phrase)
        edited.add(candidate if normalize((candidate,)) == normalize((phrase,)) else phrase)
    return tuple(sorted(edited))


def features(phrases):
    for phrase in phrases:
        tokens = TOKEN.findall(phrase)
        yield from tokens
        yield from (f"{left} {right}" for left, right in zip(tokens, tokens[1:]))


def fetch(source_dir, filename, checksum):
    return fetch_url(source_dir, filename, f"{SOURCE}/{filename}", checksum)


def fetch_url(source_dir, filename, url, checksum):
    destination = source_dir / filename
    if not destination.is_file():
        source_dir.mkdir(parents=True, exist_ok=True)
        temporary = NamedTemporaryFile(dir=source_dir, delete=False)
        temporary_path = Path(temporary.name)
        try:
            with temporary, urlopen(url, timeout=90) as response:
                shutil.copyfileobj(response, temporary, length=1024 * 1024)
                temporary.seek(0)
                if hashlib.file_digest(temporary, "sha256").hexdigest() != checksum:
                    raise ValueError(f"Download checksum mismatch for {filename}")
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)
    with destination.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != checksum:
            raise ValueError(f"File checksum mismatch for {filename}")
    return destination


def unique_postings(rows):
    """Remove exact skill-set and high-similarity description reposts."""
    parent = list(range(len(rows)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    skill_groups = {}
    for i, skills in enumerate(rows["normalized"]):
        parent[root(i)] = root(skill_groups.setdefault(skills, i))

    vectorizer = TfidfVectorizer(ngram_range=(2, 3), min_df=2, dtype=np.float32)
    vectors = vectorizer.fit_transform(rows["description"])
    for start in range(0, len(rows), 160):
        similarity = (vectors[start:start + 160] @ vectors.T).tocoo()
        selected = (similarity.data >= DESCRIPTION_SIMILARITY) & (similarity.col > similarity.row + start)
        for i, j in zip(similarity.row[selected] + start, similarity.col[selected]):
            parent[root(i)] = root(j)

    keep = []
    conflicts = 0
    grouped = rows.assign(duplicate_group=[root(i) for i in range(len(rows))]).groupby("duplicate_group")
    for _, group in grouped:
        if group["role"].nunique() == 1:
            keep.append(group["job_id"].idxmin())
        else:
            conflicts += len(group)
    return rows.loc[keep].sort_values("job_id").reset_index(drop=True), conflicts


def statistics(expected, estimated, classes=ROLE_NAMES):
    precision, recall, f1, _ = precision_recall_fscore_support(
        expected, estimated, labels=classes, average="macro", zero_division=0
    )
    return {"accuracy": float(accuracy_score(expected, estimated)), "macro_precision": float(precision),
            "macro_recall": float(recall), "macro_f1": float(f1)}


def paired_interval(expected, raw, normalized, employers):
    """Percentile interval for normalized minus raw macro-F1, bootstrapped by employer."""
    class_count = len(ROLE_NAMES)
    categories = pd.Index(ROLE_NAMES)
    target_codes = categories.get_indexer(expected)
    raw_codes = target_codes * class_count + categories.get_indexer(raw)
    normalized_codes = target_codes * class_count + categories.get_indexer(normalized)
    _, group_codes = np.unique(employers, return_inverse=True)
    group_count = len(np.unique(group_codes))
    rng = np.random.default_rng(SEED)

    def macro_f1(codes, counts):
        matrix = np.bincount(codes, weights=counts, minlength=class_count ** 2).reshape(class_count, class_count)
        total = matrix.sum(axis=0) + matrix.sum(axis=1)
        return np.divide(2 * np.diag(matrix), total, out=np.zeros(class_count), where=total != 0).mean()

    differences = np.empty(BOOTSTRAPS)
    for i in range(BOOTSTRAPS):
        sampled_groups = rng.integers(group_count, size=group_count)
        counts = np.bincount(sampled_groups, minlength=group_count)[group_codes]
        differences[i] = macro_f1(normalized_codes, counts) - macro_f1(raw_codes, counts)
    return np.quantile(differences, [0.025, 0.975]).tolist()


def save_matrix(matrix, output):
    figure, axis = plt.subplots(figsize=(5.45, 4.6), layout="constrained")
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(ROLE_NAMES)), ROLE_ABBREVIATIONS, rotation=34, ha="right", rotation_mode="anchor")
    axis.set_yticks(range(len(ROLE_NAMES)), ROLE_ABBREVIATIONS)
    axis.set_xlabel("Predicted role")
    axis.set_ylabel("Title-derived role")
    for (row, col), count in np.ndenumerate(matrix):
        axis.text(col, row, str(count), ha="center", va="center",
                  color="white" if shares[row, col] > 0.55 else "#122438", fontsize=12)
    figure.savefig(output / "confusion_matrix.pdf")
    figure.savefig(output / "confusion_matrix.png", dpi=250)
    plt.close(figure)


def prepare_dataset(data_dir):
    paths = {name: fetch(data_dir, name, checksum) for name, checksum in FILES.items()}
    jobs = pd.read_parquet(paths["jobs.parquet"])
    with paths["skills.json"].open(encoding="utf-8") as source:
        spans = json.load(source)
    if len(spans) != len(jobs) or not jobs["job_id"].is_unique:
        raise ValueError("Source row count or posting identifiers do not match the published index.")

    jobs["role"] = jobs["title"].map(role_from_title)
    mapped = jobs.dropna(subset=["role"]).copy()
    mapped["employer"] = mapped["company"].map(company_key)
    mapped["raw"] = [cleaned_skills(spans[index]) for index in mapped.index]
    eligible = mapped.loc[
        mapped["raw"].map(bool) & ~mapped["employer"].isin({"", "confidential", "company confidential", "undisclosed", "unknown"})
    ].copy()
    eligible["normalized"] = eligible["raw"].map(normalize)
    unique, conflicts = unique_postings(eligible)
    return unique, {
        "source_rows": len(jobs), "mapped_rows": len(mapped), "eligible_rows": len(eligible),
        "duplicate_conflict_rows": conflicts, "final_rows": len(unique),
    }


def fit_models(train):
    models = {"majority": DummyClassifier(strategy="most_frequent").fit(np.zeros((len(train), 1)), train["role"])}
    for name in ("raw", "normalized"):
        models[name] = make_pipeline(
            TfidfVectorizer(analyzer=features, min_df=2, sublinear_tf=True),
            logistic_classifier(),
        ).fit(train[name], train["role"])
    return models


def logistic_classifier():
    return LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000, tol=1e-4)


def run(data_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    unique, counts_summary = prepare_dataset(data_dir)
    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    folds = list(splitter.split(unique["raw"], unique["role"], groups=unique["employer"]))
    allocation = np.full(len(unique), "train", dtype=object)
    allocation[folds[0][1]] = "test"
    allocation[folds[1][1]] = "validation"
    sets = {name: unique.loc[allocation == name].copy() for name in ("train", "validation", "test")}
    if any(set(rows["role"]) != set(ROLE_NAMES) for rows in sets.values()):
        raise ValueError("A split is missing a role.")
    if any(unique.loc[allocation == a, "employer"].isin(unique.loc[allocation == b, "employer"]).any()
           for a, b in (("train", "test"), ("train", "validation"), ("test", "validation"))):
        raise ValueError("An employer crossed split boundaries.")

    train = sets["train"]
    models = fit_models(train)

    def predict(rows):
        return {name: model.predict(np.zeros((len(rows), 1)) if name == "majority" else rows[name])
                for name, model in models.items()}

    validation, test = sets["validation"], sets["test"]
    test_predictions = predict(test)
    expected = test["role"].to_numpy()
    test_scores = {name: statistics(expected, labels) for name, labels in test_predictions.items()}
    validation_scores = {name: statistics(validation["role"], labels) for name, labels in predict(validation).items()}
    best = max(("raw", "normalized"), key=lambda name: validation_scores[name]["macro_f1"])
    matrices = {name: confusion_matrix(expected, labels, labels=ROLE_NAMES) for name, labels in test_predictions.items()}
    save_matrix(matrices[best], output)

    edited = test.copy()
    edited["raw"] = test["raw"].map(perturb)
    edited["normalized"] = edited["raw"].map(normalize)
    edited_rows = (edited["raw"] != test["raw"]).to_numpy()
    if not edited["normalized"].equals(test["normalized"]):
        raise ValueError("The wording intervention did not preserve canonical phrases.")
    edited_predictions = predict(edited)

    counts = {name: {"total": int(unique["role"].eq(name).sum()),
                     **{split: int(rows["role"].eq(name).sum()) for split, rows in sets.items()}}
              for name in ROLE_NAMES}
    per_class = {}
    for model in ("raw", "normalized"):
        precision, recall, f1, support = precision_recall_fscore_support(
            expected, test_predictions[model], labels=ROLE_NAMES, zero_division=0
        )
        per_class[model] = {
            role: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])}
            for i, role in enumerate(ROLE_NAMES)
        }

    audit = {
        "dataset_revision": REVISION,
        "sha256": FILES,
        "python": sys.version.split()[0],
        "dependencies": {"numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pyarrow.__version__,
                         "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__},
        **counts_summary,
        "normalization_alias_groups": len(ALIASES),
        "roles": counts,
        "splits": {name: {"postings": len(rows), "employers": int(rows["employer"].nunique()),
                          "normalization_changed_rows": int((rows["raw"] != rows["normalized"]).sum())}
                   for name, rows in sets.items()},
        "validation": validation_scores,
        "test": test_scores,
        "correct_predictions": {name: int(np.sum(labels == expected)) for name, labels in test_predictions.items()},
        "normalized_minus_raw_macro_f1": test_scores["normalized"]["macro_f1"] - test_scores["raw"]["macro_f1"],
        "paired_employer_bootstrap_95pct_interval": paired_interval(
            expected, test_predictions["raw"], test_predictions["normalized"], test["employer"]
        ),
        "validation_selected_figure": best,
        "confusion_matrices": {name: matrix.tolist() for name, matrix in matrices.items()},
        "per_class": per_class,
        "wording_check": {
            "edited_rows": int(edited_rows.sum()),
            "metrics": {name: statistics(expected, estimates) for name, estimates in edited_predictions.items()},
            "prediction_changes_on_edited_rows": {
                name: int(((estimates != test_predictions[name]) & edited_rows).sum())
                for name, estimates in edited_predictions.items()
            },
        },
    }
    (output / "results.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    unique[["job_id", "role"]].assign(split=allocation).sort_values("job_id").to_csv(
        output / "split_assignments.csv", index=False
    )
    pd.DataFrame({"job_id": test["job_id"], "target": expected, "alias_edited": edited_rows,
                  **test_predictions, **{f"{name}_edited": p for name, p in edited_predictions.items()}}
                 ).sort_values("job_id").to_csv(output / "held_out_predictions.csv", index=False)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    options = parser.parse_args()
    run(options.data, options.output)
