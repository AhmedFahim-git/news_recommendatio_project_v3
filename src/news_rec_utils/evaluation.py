import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm import tqdm

from .config import NUM_WORKERS


# Scoring functions adapted from https://github.com/msnews/MIND/blob/master/evaluate.py
def dcg_score(y_true, y_score, k=10):
    order = np.argsort(y_score)[::-1]
    y_true = np.take(y_true, order[:k])
    gains = 2**y_true - 1
    discounts = np.log2(np.arange(len(y_true)) + 2)
    return np.sum(gains / discounts)


def ndcg_score(y_true, y_score, k=10):
    best = dcg_score(y_true, y_true, k)
    actual = dcg_score(y_true, y_score, k)
    return actual / best


def mrr_score(y_true, y_score):
    order = np.argsort(y_score)[::-1]
    y_true = np.take(y_true, order)
    rr_score = y_true / (np.arange(len(y_true)) + 1)
    return np.sum(rr_score) / np.sum(y_true)


def score_bin_row(label_sub_rank):
    labels, sub_bin_preds = label_sub_rank

    y_true = np.array(labels, dtype="float32")
    y_score = np.array(sub_bin_preds, dtype="float32")

    f1_res = f1_score(y_true, y_score, zero_division=np.nan)
    precision = precision_score(y_true, y_score, zero_division=np.nan)
    recall = recall_score(y_true, y_score, zero_division=np.nan)
    accuracy = accuracy_score(y_true, y_score)

    return f1_res, precision, recall, accuracy


def score_row(label_sub_rank):
    labels, sub_ranks, ind = label_sub_rank
    lt_len = float(len(labels))

    y_true = np.array(labels, dtype="float32")
    y_score = []

    for rank in sub_ranks:
        score_rslt = 1.0 / rank
        if score_rslt < 0 or score_rslt > 1:
            raise ValueError(
                "Line-{}: score_rslt should be int from 0 to {}".format(ind, lt_len)
            )
        y_score.append(score_rslt)

    y_true_sum = sum(y_true)
    if (len(y_true) == 1) or (y_true_sum == 0):
        return np.nan, np.nan, np.nan, np.nan

    if y_true_sum == len(y_true):
        auc = np.nan
    else:
        auc = roc_auc_score(y_true, y_score)
    mrr = mrr_score(y_true, y_score)
    ndcg5 = ndcg_score(y_true, y_score, 5)
    ndcg10 = ndcg_score(y_true, y_score, 10)

    return auc, mrr, ndcg5, ndcg10


def score_flat(
    flat_preds_input: Sequence[int] | np.ndarray,
    flat_preds_bin_input: Sequence[int] | np.ndarray,
    flat_labels_input: Sequence[int] | np.ndarray,
    num_samples: int,
) -> dict[str, float]:
    print("starting flat scoring")
    # flat_preds = np.concat(preds_input)
    # flat_labels = np.concat(labels_input)

    # precision, recall, thresholds = precision_recall_curve(flat_labels, flat_preds)
    # f1 = 2 * (precision * recall) / (precision + recall + 1e-10)
    # best_threshold = thresholds[np.nanargmax(f1)]
    #
    # flat_bin_preds = np.where(flat_preds >= best_threshold, 1, 0)

    auc = float(roc_auc_score(flat_labels_input, flat_preds_input))
    f1_res = f1_score(flat_labels_input, flat_preds_bin_input)
    accuracy = accuracy_score(flat_labels_input, flat_preds_bin_input)
    precision = precision_score(flat_labels_input, flat_preds_bin_input)
    recall = recall_score(flat_labels_input, flat_preds_bin_input)
    return {
        "auc": auc,
        "f1_score": f1_res,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "num_samples": num_samples,
    }


def score_bin_rank(
    bin_preds_input: Sequence[Sequence[int]] | np.ndarray,
    labels_input: Sequence[Sequence[int]] | np.ndarray,
) -> dict[str, float]:
    pool_submit = zip(labels_input, bin_preds_input)
    print("starting scoring")

    with ProcessPoolExecutor(NUM_WORKERS) as executor:
        f1_res, precision, recall, accuracy = zip(
            *tqdm(executor.map(score_bin_row, pool_submit), total=len(bin_preds_input))
        )

    return {
        "f1_score": np.nanmean(f1_res).item(),
        "precision": np.nanmean(precision).item(),
        "recall": np.nanmean(recall).item(),
        "accuracy": np.nanmean(accuracy).item(),
        "num_samples": len(bin_preds_input),
    }


def score(
    preds_input: Sequence[Sequence[int]] | np.ndarray,
    labels_input: Sequence[Sequence[int]] | np.ndarray,
    imp_ids: Sequence[str] = [],
    debug_dir: Optional[Path] = None,
) -> dict[str, float]:
    pool_submit = zip(labels_input, preds_input, range(len(preds_input)))
    print("starting scoring")

    with ProcessPoolExecutor(NUM_WORKERS) as executor:
        aucs, mrrs, ndcg5s, ndcg10s = zip(
            *tqdm(executor.map(score_row, pool_submit), total=len(preds_input))
        )

    if debug_dir and (len(imp_ids) > 0):
        try:
            assert len(imp_ids) == len(preds_input), (
                "Number of impression ids should be same as the number of preds"
            )
            debug_dir.mkdir(parents=True, exist_ok=True)
            with open(debug_dir / "debug_json.json") as f:
                json.dump(
                    {
                        "ImpressionID": list(imp_ids),
                        "auc": aucs,
                        "mrr": mrrs,
                        "ndcg5": ndcg5s,
                        "ndcg10": ndcg10s,
                        "preds": preds_input,
                        "labels": labels_input,
                    },
                    f,
                )
        except:
            print("Debug not possible due to error")
    return {
        "auc": np.nanmean(aucs).item(),
        "mrr": np.nanmean(mrrs).item(),
        "ndcg5": np.nanmean(ndcg5s).item(),
        "ndcg10": np.nanmean(ndcg10s).item(),
        "num_samples": len(preds_input),
    }
