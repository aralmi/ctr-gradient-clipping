import copy
import csv
import gzip
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq
import torch
from torch import nn

from .clipping import ClippedAdam, GradientClipper, OPTIMIZER_METHODS, norm
from .metrics import calibrated_results, classification_metrics, fit_temperature, prediction_drift
from .models import CTRLogistic, CTRMLP


GRAD_FIELDS = (
    "step", "phase", "epoch", "loss", "raw_norm", "clipped_norm", "coef",
    "triggered", "moment_reset", "injected_spike", "lr", "update_norm", "time_ms",
)


CRITEO_CATEGORIES = [f"C{i}" for i in range(1, 27)]
CRITEO_NUMBERS = [f"I{i}" for i in range(1, 14)]
ATTRIBUTION_CATEGORIES = ["campaign", *[f"cat{i}" for i in range(1, 10)]]
ATTRIBUTION_NUMBERS = ["relative_hour_sin", "relative_hour_cos"]
SECONDS_PER_DAY = 86_400


def _read_criteo(path, rows, buckets, seed):
    table = pq.read_table(path, columns=["label", *CRITEO_CATEGORIES, *CRITEO_NUMBERS])
    if not 20 <= rows <= len(table):
        raise ValueError(f"rows must be between 20 and {len(table)}")
    indices = np.random.default_rng(seed).permutation(len(table))[:rows]
    table = table.take(indices)

    labels = table["label"].to_numpy()
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Criteo labels must be binary")
    categories = []
    for name in CRITEO_CATEGORIES:
        column = table[name].combine_chunks()
        valid = column.is_valid().to_numpy(zero_copy_only=False)
        ids = column.fill_null(0).to_numpy()
        categories.append(np.where(valid & (ids >= 0), ids % (buckets - 1) + 1, 0))
    values = np.column_stack([table[name].to_numpy() for name in CRITEO_NUMBERS])
    missing = ~np.isfinite(values)
    values[missing] = 0
    numbers = np.concatenate((values, missing), axis=1)
    names = CRITEO_NUMBERS + [f"{name}_missing" for name in CRITEO_NUMBERS]
    return indices, labels, np.column_stack(categories), numbers, CRITEO_CATEGORIES, names


def _sample_days(reader, per_day, seed, time_column, day_unit, window=None):
    rng = np.random.default_rng(seed)
    pending = []
    cutoff = 1.0
    count = 0
    rows_seen = 0
    current_day = None
    last_time = 0
    samples = []

    def compact(parts):
        table = pa.concat_tables(parts)
        priorities = table["priority"].to_numpy()
        if len(table) <= per_day:
            return table, 1.0
        selected = np.argpartition(priorities, per_day - 1)[:per_day]
        return table.take(selected), float(priorities[selected].max())

    for batch in reader:
        table = pa.Table.from_batches([batch])
        timestamps = table[time_column].to_numpy()
        if (table[time_column].null_count or np.any(np.diff(timestamps) < 0)
                or timestamps[0] < last_time):
            raise ValueError("Expected rows sorted by valid timestamps")
        last_time = timestamps[-1]
        days = timestamps // day_unit
        splits = np.flatnonzero(np.diff(days)) + 1
        for positions in np.split(np.arange(len(table)), splits):
            day = int(days[positions[0]])
            if window is not None and day < window.start:
                continue
            if window is not None and day >= window.stop:
                if pending:
                    samples.append(compact(pending)[0])
                return _finish_days(samples)
            if current_day is not None and day != current_day:
                samples.append(compact(pending)[0])
                pending, cutoff, count = [], 1.0, 0
            current_day = day
            priority = rng.random(len(positions))
            keep = priority < cutoff
            if keep.any():
                selected = positions[keep]
                part = table.take(selected)
                part = part.append_column("priority", pa.array(priority[keep]))
                part = part.append_column("row_id", pa.array(rows_seen + selected))
                pending.append(part)
                count += len(part)
                if count > 2 * per_day:
                    table_compact, cutoff = compact(pending)
                    pending, count = [table_compact], len(table_compact)
        rows_seen += len(table)
    if pending:
        samples.append(compact(pending)[0])
    if window is not None:
        raise ValueError("Source ended before the selected daily window completed")
    return _finish_days(samples)


def _finish_days(samples):
    if len(samples) != 10:
        raise ValueError(f"Expected 10 daily partitions, found {len(samples)}")
    return pa.concat_tables(samples).sort_by([("row_id", "ascending")])


def _read_attribution(path, per_day, buckets, seed, start_day=0):
    if per_day < 1:
        raise ValueError("per_day must be positive")
    if start_day < 0:
        raise ValueError("start_day must be non-negative")
    window = range(start_day, start_day + 10)
    columns = {"click": pa.int8(), "timestamp": pa.int64()}
    columns.update({field: pa.int64() for field in ATTRIBUTION_CATEGORIES})
    with gzip.open(path, "rb") as stream:
        reader = arrow_csv.open_csv(
            stream,
            read_options=arrow_csv.ReadOptions(block_size=8 * 1024 * 1024),
            parse_options=arrow_csv.ParseOptions(delimiter="\t"),
            convert_options=arrow_csv.ConvertOptions(
                include_columns=list(columns), column_types=columns,
            ),
        )
        table = _sample_days(reader, per_day, seed, "timestamp", SECONDS_PER_DAY, window)

    labels = table["click"].to_numpy()
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Criteo Attribution click labels must be binary")
    timestamps = table["timestamp"].to_numpy()
    day_index = timestamps // SECONDS_PER_DAY
    if not np.array_equal(np.unique(day_index), np.asarray(window)):
        raise ValueError("Expected ten consecutive 24-hour windows in the selected range")
    dates = np.asarray([f"day_{i:02d}" for i in window])[day_index - start_day]
    angle = (timestamps % SECONDS_PER_DAY) * (2 * np.pi / SECONDS_PER_DAY)
    numbers = np.column_stack((np.sin(angle), np.cos(angle)))
    categories = []
    for name in ATTRIBUTION_CATEGORIES:
        values = table[name].combine_chunks().fill_null(-1).to_numpy()
        categories.append(np.where(values >= 0, 1 + values % (buckets - 1), 0))
    return (
        table["row_id"].to_numpy(), labels, np.column_stack(categories), numbers,
        ATTRIBUTION_CATEGORIES, ATTRIBUTION_NUMBERS, dates,
    )


def _random_splits(rows):
    train_end = rows * 8 // 10
    valid_end = rows * 9 // 10
    return {
        "train": slice(0, train_end),
        "validation": slice(train_end, valid_end),
        "test": slice(valid_end, rows),
    }


def _temporal_splits(dates):
    days = np.unique(dates)
    if len(days) != 10:
        raise ValueError(f"Temporal split requires 10 days, found {len(days)}")
    return {
        "train": np.flatnonzero(dates <= days[5]),
        "validation": np.flatnonzero(dates == days[6]),
        "test": np.flatnonzero(dates == days[7]),
        **{f"day_{i}": np.flatnonzero(dates == day) for i, day in enumerate(days)},
    }


def prepare_criteo(source, out, *, rows=1_000_000, seed=42):
    """Prepare the 80/10/10 random split for the static experiments."""
    buckets = 2048
    features = _read_criteo(source, rows, buckets, seed)
    return _write_splits(source, out, features, _random_splits(rows), "criteo", buckets, seed)


def prepare_attribution(source, out, *, per_day=300_000, start_day=0, seed=42):
    """Prepare one ten-day window, using the same sample on every model run."""
    buckets = 8192
    features = _read_attribution(source, per_day, buckets, seed, start_day)
    dates = features[-1]
    metadata = _write_splits(
        source, out, features[:-1], _temporal_splits(dates), "criteo_attribution",
        buckets, seed, dates=dates, start_day=start_day,
    )
    if any(metadata["splits"][f"day_{i}"]["rows"] != per_day for i in range(10)):
        raise ValueError(f"{source} has fewer than {per_day} rows in a selected day.")
    return metadata


def _write_splits(source, out, features, splits, dataset, buckets, seed, *, dates=None,
                  start_day=0):
    rows, labels, categories, numbers, cat_names, num_names = features
    out.mkdir(parents=True, exist_ok=False)
    with source.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    stats = {
        "dataset": dataset, "source_sha256": checksum, "split_seed": seed,
        "categorical": cat_names, "numeric": num_names,
        "cardinalities": [buckets] * len(cat_names), "splits": {},
    }
    if dates is not None:
        stats["start_day"] = start_day
    for name, indices in splits.items():
        columns = {
            "row_id": pa.array(rows[indices], type=pa.uint64()),
            "label": pa.array(labels[indices], type=pa.int8()),
        }
        columns.update({col: pa.array(categories[indices, i], type=pa.int32())
                        for i, col in enumerate(cat_names)})
        columns.update({col: pa.array(numbers[indices, i], type=pa.float32())
                        for i, col in enumerate(num_names)})
        if dates is not None:
            columns["date"] = pa.array(dates[indices], type=pa.string())
        pq.write_table(pa.table(columns), out / f"{name}.parquet")
        stats["splits"][name] = {
            "rows": len(columns["label"]), "ctr": float(labels[indices].mean()),
        }
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def load_split(path, metadata):
    table = pq.read_table(path)
    categories = np.column_stack([table[key].to_numpy() for key in metadata["categorical"]])
    numbers = np.column_stack([table[key].to_numpy() for key in metadata["numeric"]])
    labels = table["label"].to_numpy().astype(np.float32)
    return table["row_id"].to_numpy(), (
        torch.from_numpy(categories).long(), torch.from_numpy(numbers), torch.from_numpy(labels)
    )


def predict(model, split, batch_size):
    model.eval()
    ids, (categories, numbers, labels) = split
    with torch.inference_mode():
        logits = torch.cat([
            model(cat_batch, num_batch)
            for cat_batch, num_batch in zip(categories.split(batch_size), numbers.split(batch_size))
        ])
    predictions = logits.sigmoid().numpy()
    return pa.table({
        "row_id": ids, "label": labels.numpy(), "logit": logits.numpy(), "prediction": predictions,
    })


def scores(predictions):
    return classification_metrics(predictions["label"].to_numpy(),
                                  predictions["prediction"].to_numpy())


class Training:
    def __init__(self, config, metadata):
        self.batch_size = config["batch_size"]
        if self.batch_size < 2:
            raise ValueError("BatchNorm requires batch size >= 2")
        architecture = config.get("architecture", "mlp")
        inputs = (metadata["cardinalities"], len(metadata["numeric"]))
        if architecture == "mlp":
            self.model = CTRMLP(*inputs, config["embedding_dim"], config["dropout"])
        elif architecture == "logistic":
            self.model = CTRLogistic(*inputs)
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        self.parameters = list(self.model.parameters())
        method = config["method"]
        options = config.get("method_options", {})
        betas = tuple(config.get("betas", (0.9, 0.999)))
        kwargs = dict(lr=config["lr"], betas=betas, weight_decay=config["weight_decay"])
        if method in ("cowclip", "spectra") and architecture != "mlp":
            raise ValueError(f"{method} requires the MLP architecture")
        self.method = method
        if method in OPTIMIZER_METHODS:
            params = self.parameters
            if method == "spectra":
                embedding_ids = {id(table.weight) for table in self.model.embeddings}
                params = [
                    {"params": [p for p in self.parameters if id(p) in embedding_ids],
                     "spectral": False},
                    {"params": [p for p in self.parameters if id(p) not in embedding_ids]},
                ]
            self.optimizer = ClippedAdam(params, method, **kwargs, **options)
            self.clipper = GradientClipper("none")
        else:
            self.optimizer = torch.optim.AdamW(self.parameters, **kwargs)
            self.clipper = GradientClipper(method, **options)
        self.loss_function = nn.BCEWithLogitsLoss()
        self.steps = 0
        self.spike_steps = set(config.get("spike_steps", ()))
        self.spike_factor = config.get("spike_factor", 1.0)

    def epoch(self, data, writer, phase, epoch, lr, warmup=0):
        self.model.train()
        rows = len(data[2])
        if rows < 2:
            raise ValueError("BatchNorm requires at least two training rows")
        batches = list(torch.randperm(rows).split(self.batch_size))
        if len(batches[-1]) == 1:
            batches[-2:] = [torch.cat(batches[-2:])]
        epoch_loss = 0.0
        for indices in batches:
            step_start = time.perf_counter()
            self.steps += 1
            step_lr = lr * min(1.0, self.steps / warmup) if warmup else lr
            for group in self.optimizer.param_groups:
                group["lr"] = step_lr
            self.optimizer.zero_grad(set_to_none=True)
            categories = data[0][indices]
            loss = self.loss_function(self.model(categories, data[1][indices]), data[2][indices])
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Non-finite loss at step {self.steps}")
            loss.backward()
            injected = self.steps in self.spike_steps
            if injected:
                for parameter in self.parameters:
                    if parameter.grad is not None:
                        parameter.grad.mul_(self.spike_factor)
            if self.method == "cowclip":
                raw, clipped, triggered = self.clipper.clip(
                    self.parameters, embeddings=self.model.embeddings, categories=categories,
                )
            else:
                raw, clipped, triggered = self.clipper.clip(self.parameters)
            previous = [p.detach().clone() for p in self.parameters]
            self.optimizer.step()
            reset = False
            if isinstance(self.optimizer, ClippedAdam):
                stats = self.optimizer.last_stats
                clipped, triggered, reset = (
                    stats["moment_input_norm"], stats["triggered"], stats["moment_reset"]
                )
            update = norm(p.detach() - old for p, old in zip(self.parameters, previous))
            if not math.isfinite(update):
                raise FloatingPointError(f"Non-finite update at step {self.steps}")
            value = loss.item()
            epoch_loss += value * len(indices)
            writer.writerow(dict(
                step=self.steps, phase=phase, epoch=epoch, loss=value, raw_norm=raw,
                clipped_norm=clipped, coef=clipped / raw if raw else 1.0,
                triggered=int(triggered), moment_reset=int(reset), injected_spike=int(injected), lr=step_lr,
                update_norm=update, time_ms=(time.perf_counter() - step_start) * 1000,
            ))
        return epoch_loss / rows


def evaluate_daily(trainer, load, validation_predictions, validation, config, out, writer, log):
    save_predictions = config.get("save_predictions", True)
    frozen = copy.deepcopy(trainer.model)
    temperature = fit_temperature(validation_predictions)
    prior_reference = validation_predictions["prediction"].to_numpy()
    records = []
    tables = []
    for day in range(6, 10):
        name = f"day_{day}"
        daily = load(name)
        for variant, model in (("frozen", frozen), ("updated", trainer.model)):
            predictions = predict(model, daily, trainer.batch_size)
            metrics = scores(predictions)
            calibration, predictions = calibrated_results(predictions, temperature)
            record = {"day": day, "variant": variant, **metrics, "calibration": calibration}
            if variant == "updated":
                reference = predict(model, validation, trainer.batch_size)["prediction"].to_numpy()
                record["reference_drift"] = prediction_drift(prior_reference, reference)
                prior_reference = reference
            records.append(record)
            if save_predictions:
                tables.append(predictions.append_column("day", pa.repeat(day, len(predictions)))
                              .append_column("variant", pa.repeat(variant, len(predictions))))
            print(f"day={day} {variant}: auc={metrics['auc']:.6f} "
                  f"logloss={metrics['logloss']:.6f} ece={metrics['ece']:.6f}", file=log)
        if day < 9:
            for epoch in range(1, config.get("finetune_epochs", 1) + 1):
                trainer.epoch(
                    daily[1], writer, name, epoch, config.get("finetune_lr", 0.0003),
                )
    if save_predictions:
        pq.write_table(pa.concat_tables(tables), out / "predictions.parquet")
    with (out / "per_day_metrics.csv").open("w", newline="") as stream:
        fields = ("day", "variant", "rows", "ctr", "auc", "logloss", "brier", "ece")
        table = csv.DictWriter(stream, fields, extrasaction="ignore")
        table.writeheader()
        table.writerows(records)
    return records


def run(config, out):
    start = time.perf_counter()
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config.get("threads", 4))
    torch.use_deterministic_algorithms(True)

    directory = Path(config["data"])
    metadata = json.loads((directory / "stats.json").read_text())

    def load(name):
        return load_split(directory / f"{name}.parquet", metadata)

    daily = config.get("mode", "static") == "daily"
    if daily:
        if metadata["dataset"] not in ("avazu", "criteo_attribution"):
            raise ValueError("Daily mode requires a temporal dataset")
        days = [load(f"day_{i}")[1] for i in range(5)]
        train = tuple(torch.cat(parts) for parts in zip(*days))
        del days
        validation = load("day_5")
    else:
        _, train = load("train")
        validation = load("validation")
    trainer = Training(config, metadata)
    method = config["method"]
    epochs = []
    metrics = {
        "seed": seed, "method": method, "source_sha256": metadata["source_sha256"],
        "architecture": config.get("architecture", "mlp"),
        "train_rows": len(train[2]), "parameters": sum(p.numel() for p in trainer.parameters),
        "epochs": epochs,
    }
    with (out / "grad_stats.csv").open("w", newline="") as grad_file, (
        out / "train.log"
    ).open("w", buffering=1) as log:
        writer = csv.DictWriter(grad_file, fieldnames=GRAD_FIELDS)
        writer.writeheader()
        print(
            f"dataset={metadata['dataset']} source_sha256={metadata['source_sha256']} "
            f"seed={seed} method={method} torch={torch.__version__}",
            file=log,
        )
        try:
            for epoch in range(1, config["epochs"] + 1):
                loss = trainer.epoch(
                    train, writer, "pretrain" if daily else "train", epoch,
                    config["lr"], config.get("warmup_steps", 0),
                )
                predictions = predict(trainer.model, validation, trainer.batch_size)
                epochs.append({"epoch": epoch, "train_loss": loss, **scores(predictions)})
                print(json.dumps({key: value for key, value in epochs[-1].items()
                                  if key != "reliability"}), file=log)
            if daily:
                del train
                metrics["daily"] = evaluate_daily(
                    trainer, load, predictions, validation, config, out, writer, log,
                )
            elif config.get("evaluate_test", False):
                temperature = fit_temperature(predictions)
                test = predict(trainer.model, load("test"), trainer.batch_size)
                metrics["test"] = scores(test)
                metrics["calibration"], test = calibrated_results(test, temperature)
                if config.get("save_predictions", True):
                    pq.write_table(test, out / "predictions.parquet")
        except FloatingPointError as error:
            print(f"Step {trainer.steps}: {error}", file=log)
            raise
        metrics["steps"] = trainer.steps
        metrics["seconds"] = time.perf_counter() - start
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        print(f"Completed {trainer.steps} steps in {metrics['seconds']:.2f} s", file=log)
    if config.get("verbose", True):
        print(f"{out}: steps={trainer.steps}, validation AUC={epochs[-1]['auc']:.6f}, "
              f"validation LogLoss={epochs[-1]['logloss']:.6f}", flush=True)
    return metrics
