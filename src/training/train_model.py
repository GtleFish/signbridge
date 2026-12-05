"""Train and compare two SignBridge LSTMs on the same clip-level split."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tensorflow import keras

from src.data.labels import EXCLUDED_LABELS
from src.web.vsl_engine import LANDMARK_FPS, _GestureEvidence, _LandmarkSampler

parser = argparse.ArgumentParser(description="Train SignBridge with clip-level holdouts.")
parser.add_argument("run", type=Path, nargs="?", default=Path("models/training"), help="Directory created by src.data.extract_clips")
parser.add_argument("--epochs", type=int, default=60)
parser.add_argument("--webcam", action="store_true", help="Train for reduced webcam FPS and compare with the release")
parser.add_argument("--output", type=Path, help="Separate directory for trained models and results")
args = parser.parse_args()
RUN = args.run
OUTPUT = args.output or RUN
OUTPUT.mkdir(parents=True, exist_ok=True)
SEED = 42
WINDOW = 30
split_rng = np.random.default_rng(SEED)
keras.utils.set_random_seed(SEED)
tf.config.threading.set_intra_op_parallelism_threads(6)
tf.config.threading.set_inter_op_parallelism_threads(2)
rows = [json.loads(line) for line in (RUN / "extraction.jsonl").read_text().splitlines()]

def segments(row):
    with np.load(RUN / "landmarks" / f"{row['sha256']}.npz", allow_pickle=False) as source:
        for key in source.files:
            sequence = source[key]
            if row["fps"] > 45:
                indices = np.arange(0, len(sequence), row["fps"] / 30).astype(int)
                sequence = sequence[indices]
            if len(sequence) >= WINDOW:
                yield sequence

clips = defaultdict(list)
for row in rows:
    if row.get("windows", 0) and row["label"] not in EXCLUDED_LABELS:
        if row["fps"] > 45:
            row["windows"] = sum(1+(len(sequence)-WINDOW)//5 for sequence in segments(row))
        if row["windows"]:
            clips[row["label"]].append(row)
vocabulary_path = Path(__file__).resolve().parents[1] / "web/config/vocabulary.json"
vocabulary = json.loads(vocabulary_path.read_text(encoding="utf-8"))
if set(clips) != set(vocabulary):
    raise ValueError(
        f"Dataset and vocabulary differ. Missing clips: {sorted(vocabulary.keys() - clips.keys())}; "
        f"unknown labels: {sorted(clips.keys() - vocabulary.keys())}"
    )
actions = sorted(clips)
label_index = {name:i for i,name in enumerate(actions)}
by_split = defaultdict(list)
manifest = []
for label, labeled in sorted(clips.items()):
    # The singleton legacy clips are training-only: they may have trained the baseline.
    legacy = [r for r in labeled if Path(r["clip"]).stem.upper() == label]
    recent = [r for r in labeled if r not in legacy]
    order = split_rng.permutation(len(recent))
    if len(order) < 3:
        raise ValueError(f"{label} requires at least three usable independent clips")
    n_eval = min(max(1, round(0.2 * len(order))), (len(order)-1)//2)
    for split, indexes in [("test",order[:n_eval]), ("val",order[n_eval:2*n_eval]),
                           ("train",order[2*n_eval:])]:
        spread = [recent[i] for i in indexes]
        if split == "train":
            spread += legacy
        by_split[split].extend(spread)
        manifest.extend(dict(r, split=split) for r in spread)
    print(label, [sum(r["label"] == label for r in by_split[s]) for s in ("train","val","test")], flush=True)

def windows(segment, mode):
    starts = np.arange(0, len(segment)-WINDOW+1, 5 if mode != "dense" else 1)
    if mode == "train" and len(starts) > 16:
        starts = starts[np.linspace(0, len(starts)-1, 16).astype(int)]
    return np.stack([segment[i:i+WINDOW] for i in starts])

def features(positions):
    velocity = np.zeros_like(positions)
    velocity[:,1:] = np.diff(positions, axis=1)
    return np.concatenate((positions,velocity),axis=-1)

def webcam_windows(segment, fps, mode, window_size=WINDOW):
    sampler = _LandmarkSampler()
    samples, captured_ends = [], []
    source_indices = np.arange(0, len(segment), LANDMARK_FPS / fps).astype(int)
    for index, source in enumerate(source_indices):
        _, added = sampler.push(index / fps, segment[source])
        samples.extend(added)
        if added and len(samples) >= window_size:
            captured_ends.append(len(samples))
    if mode == "train" and len(captured_ends) > 16:
        indexes = np.linspace(0, len(captured_ends) - 1, 16).astype(int)
        captured_ends = [captured_ends[i] for i in indexes]
    return np.asarray([samples[end - window_size:end] for end in captured_ends], dtype=np.float32).reshape(
        -1, window_size, 126)


def build(split, mode, fps=None, window_size=WINDOW):
    X, Y, clips_and_slices = [], [], []
    start = 0
    for r in by_split[split]:
        clip_windows = [
            webcam_windows(sequence, fps, mode, window_size) if fps else windows(sequence, mode)
            for sequence in segments(r)
        ]
        bounds = []
        for array in clip_windows:
            if not len(array):
                continue
            X.append(array)
            Y.extend([label_index[r["label"]]] * len(array))
            bounds.append((start, start + len(array)))
            start += len(array)
        clips_and_slices.append((r,bounds))
    return np.concatenate(X), np.asarray(Y, dtype=int), clips_and_slices

train, ytrain, _ = build("train", "train")
def augment(positions):
    """Warp time, gently rotate, and perturb only detected hands."""
    rng = np.random.default_rng(SEED)
    hands = positions.reshape(-1, WINDOW, 2, 21, 3)
    timeline = np.linspace(0, 1, WINDOW, dtype=np.float32)
    # Keep both endpoints and the order of every frame.
    strength = rng.uniform(-0.12, 0.12, (len(hands), 1))
    source = (timeline + strength * np.sin(np.pi * timeline)) * (WINDOW - 1)
    source = np.clip(source, 0, WINDOW - 1)
    source[:, [0, -1]] = [0, WINDOW - 1]
    left = source.astype(int)
    right = np.minimum(left + 1, WINDOW - 1)
    weight = (source - left)[..., None, None, None].astype(np.float32)
    sample = np.arange(len(hands))[:, None]
    before, after = hands[sample, left], hands[sample, right]
    both = np.any(before, axis=(-2, -1), keepdims=True) & np.any(after, axis=(-2, -1), keepdims=True)
    nearest = np.where(weight < 0.5, before, after)
    warped = np.where(both, before + weight * (after - before), nearest)
    present = np.any(warped, axis=(-2, -1), keepdims=True)
    angle = rng.uniform(-0.08, 0.08, (len(hands), 1, 1, 1)).astype(np.float32)
    x, y = warped[..., 0] - 0.5, warped[..., 1] - 0.5
    warped[..., 0] = 0.5 + np.cos(angle) * x - np.sin(angle) * y
    warped[..., 1] = 0.5 + np.sin(angle) * x + np.cos(angle) * y
    noise = rng.normal(0, 0.0015, warped.shape).astype(np.float32)
    return np.where(present, warped + noise, 0).reshape(positions.shape)


val, yval, vslices = build("val", "dense", fps=15) if args.webcam else build("val", "val")
val = features(val)
test, ytest, tslices = build("test", "dense")
test = features(test)
assert len({r["sha256"] for r in manifest}) == len(manifest)
(OUTPUT / "split.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"Clips (train/val/test): {[len(by_split[s]) for s in ('train', 'val', 'test')]}", flush=True)
print(f"Windows (train/val/test): {len(train)}, {len(val)}, {len(test)}", flush=True)

def clip_means(prob, slices):
    return np.stack([np.concatenate([prob[a:b] for a,b in bounds]).mean(axis=0)
                     if bounds else np.zeros(prob.shape[1])
                     for _,bounds in slices])

def classify(label_names, prob, slices):
    return [label_names[index] if bounds else ""
            for index, (_, bounds) in zip(clip_means(prob, slices).argmax(axis=-1), slices)]

def expected(slices):
    return [r["label"] for r,_ in slices]

class ClipMetrics(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        probs = self.model.predict(val, batch_size=128, verbose=0)
        pred = classify(actions, probs, vslices)
        actual = expected(vslices)
        score = f1_score(actual,pred,labels=sorted(set(actual)),average="macro",zero_division=0)
        logs["val_clip_f1"] = score
        logs["val_clip_accuracy"] = accuracy_score(actual,pred)
        print(f"epoch={epoch+1:03d} loss={logs['loss']:.4f} acc={logs['accuracy']:.4f} "
              f"val_loss={logs['val_loss']:.4f} val_acc={logs['val_accuracy']:.4f} "
              f"val_clip_acc={logs['val_clip_accuracy']:.4f} val_clip_f1={score:.4f}",flush=True)

def fit_variant(name, positions, targets):
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    run = OUTPUT / name
    run.mkdir(exist_ok=True)
    checkpoint = run / "vsl_model.keras"
    inputs = features(positions)
    class_weights = np.sqrt(len(targets) / (len(actions) * np.bincount(targets, minlength=len(actions))))
    print(f"Training {name} with {len(inputs)} windows", flush=True)
    model = keras.Sequential([
        keras.Input((30,252)), keras.layers.LSTM(96,return_sequences=True),
        keras.layers.Dropout(0.22), keras.layers.LSTM(64), keras.layers.Dropout(0.25),
        keras.layers.Dense(64,activation="relu"), keras.layers.Dropout(0.2),
        keras.layers.Dense(len(actions),activation="softmax")],name="VSL_LSTM")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.002,clipnorm=1.0),
                  loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    model.fit(
        inputs, targets, batch_size=64, epochs=args.epochs, validation_data=(val,yval),
        verbose=0, class_weight=dict(enumerate(class_weights)),
        callbacks=[
            keras.callbacks.TerminateOnNaN(), ClipMetrics(),
            keras.callbacks.CSVLogger(run / "epochs.csv"),
            keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_clip_f1", mode="max", save_best_only=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=.5, patience=5, min_lr=0.00005),
            keras.callbacks.EarlyStopping(monitor="val_clip_f1", mode="max", patience=12),
        ],
    )
    np.save(run / "actions.npy", np.asarray(actions))
    (run / "vocabulary.json").write_text(
        json.dumps(vocabulary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (run / "epochs.csv").open(newline="", encoding="utf-8") as stream:
        epochs = list(csv.DictReader(stream))
    best = max(epochs, key=lambda row: float(row["val_clip_f1"]))
    return keras.models.load_model(checkpoint, compile=False), {
        "best_epoch": int(best["epoch"]) + 1,
        "epochs_run": len(epochs),
        "validation_clip_macro_f1": float(best["val_clip_f1"]),
        "validation_clip_accuracy": float(best["val_clip_accuracy"]),
    }

def evaluate(network, labels, test, ytest, tslices):
    probs = network.predict(test,batch_size=128,verbose=0)
    assert np.isfinite(probs).all() and np.allclose(probs.sum(axis=1),1,atol=1e-5)
    pred = classify(labels,probs,tslices)
    actual = expected(tslices)
    decisions = []
    for _, bounds in tslices:
        evidence = _GestureEvidence()
        for start, end in bounds:
            for prediction in probs[start:end]:
                evidence.add(prediction)
        decision = evidence.decide(labels)
        decisions.append(decision[0] if decision else None)
    report_labels = sorted(set(actual))
    confusion_labels = sorted(set(actual)|set(pred))
    result = {
        "clip_accuracy": accuracy_score(actual,pred),
        "window_accuracy": accuracy_score([actions[i] for i in ytest],[labels[i] for i in probs.argmax(axis=1)]),
        "macro_f1":f1_score(actual,pred,labels=report_labels,average="macro",zero_division=0),
        "gesture_correct": sum(decision == label for label, decision in zip(actual, decisions)),
        "gesture_wrong": sum(decision is not None and decision != label
                             for label, decision in zip(actual, decisions)),
        "gesture_retry": sum(decision is None for decision in decisions),
        "per_class":classification_report(actual,pred,labels=report_labels,output_dict=True,zero_division=0),
        "confusion_labels":confusion_labels,
        "confusion_matrix":confusion_matrix(actual,pred,labels=confusion_labels).tolist(),
        "predictions": [
            dict(clip=row["clip"], expected=label, predicted=prediction, decision=decision)
            for (row, _), label, prediction, decision in zip(tslices, actual, pred, decisions)
        ],
    }
    return result


if args.webcam:
    train15, targets15, _ = build("train", "train", fps=15)
    train24, targets24, _ = build("train", "train", fps=24)
    positions = np.concatenate((train, augment(train), train15, augment(train24)))
    targets = np.concatenate((ytrain, ytrain, targets15, targets24))
    candidate, validation = fit_variant("webcam", positions, targets)
    release_dir = Path(__file__).resolve().parents[2] / "models/release"
    release = keras.models.load_model(release_dir / "vsl_model.keras", compile=False)
    release_labels = np.load(release_dir / "actions.npy", allow_pickle=False).tolist()
    comparison = {}
    for fps in (15, 24, 30):
        samples, targets, slices = build("test", "dense", fps=fps)
        inputs = features(samples)
        release_inputs, release_targets, release_slices = inputs, targets, slices
        if release.input_shape[1] != WINDOW:
            positions, release_targets, release_slices = build(
                "test", "dense", fps=fps, window_size=release.input_shape[1])
            release_inputs = features(positions)
        comparison[fps] = {
            "release": evaluate(release, release_labels, release_inputs, release_targets, release_slices),
            "candidate": evaluate(candidate, actions, inputs, targets, slices),
        }
        for name, result in comparison[fps].items():
            print(fps, name, {key: result[key] for key in
                  ("macro_f1", "gesture_correct", "gesture_wrong", "gesture_retry")}, flush=True)
    (OUTPUT / "evaluation.json").write_text(
        json.dumps(dict(validation=validation, comparison=comparison), indent=2), encoding="utf-8")
    raise SystemExit(0)


results = {}
for name, positions, targets in (
    ("baseline", train, ytrain),
    ("augmented", np.concatenate((train, augment(train))), np.tile(ytrain, 2)),
):
    network, validation_metrics = fit_variant(name, positions, targets)
    metrics = dict(validation_metrics, **evaluate(network, actions, test, ytest, tslices))
    results[name] = metrics
    print(name, {key: value for key, value in metrics.items() if not isinstance(value, (list, dict))},
          flush=True)

selected = max(results, key=lambda name: results[name]["validation_clip_macro_f1"])
summary = dict(results, actions=actions, seed=SEED, selected_by_validation=selected,
               clips={split: len(by_split[split]) for split in ("train", "val", "test")},
               windows=dict(train=len(train), validation=len(val), test=len(test)))
(RUN / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
