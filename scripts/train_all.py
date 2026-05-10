import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from news_rec_utils.components import (
    AttentionComponent,
    LoadEmbeddingComponent,
    TransformData,
)
from news_rec_utils.config import NewsDataset
from news_rec_utils.data_utils import group_items, load_dataset, rank_group_preds
from news_rec_utils.evaluation import score, score_bin_rank, score_flat
from news_rec_utils.pipeline import Pipeline


def main():
    data_dir = Path("data")
    log_dir = Path("logs")
    ckpt_root_dir = Path("models")
    # save_dir = Path("embeddings")
    save_dir = Path("data/zh")

    if (log_dir / "final_scores.jsonl").exists():
        with open(log_dir / "final_scores.jsonl") as f:
            prev_exps = set([json.loads(line)["exp_name"] for line in f])
    else:
        prev_exps = set()

    exp_list_df = pd.read_csv("exp_list_lang.csv")
    for _, data in exp_list_df.iterrows():
        exp_name = data["ID"]
        name_parts = exp_name.split("::")

        # exp_name = "Qwen/Qwen3-Embedding-8B_title_50_EOS_Query_Query_Attention Poolingv5_MarginRankingLoss"

        exp_name = exp_name + "_fs_zh"  # For fs lang

        rng = np.random.default_rng(1234)
        train_behaviors, train_news_feat_dict = load_dataset(
            data_dir, NewsDataset.MINDsmall_train, random_state=rng
        )
        val_behaviors, val_news_feat_dict = load_dataset(
            data_dir, NewsDataset.MINDsmall_dev, random_state=rng
        )

        transform_component = TransformData()
        # fake_component = FakeClassComponent(
        #     embedding_model=name_parts[0].replace("query_", ""),
        #     embedding_dim=int(name_parts[2]),
        # )
        # load_title_component = LoadEmbeddingComponent(
        #     save_dir, embedding_prefix=f"{name_parts[0]}_title"
        # )
        # fake_class_eval_component = FakeClassificationEvalComponent(
        #     embedding_model=name_parts[0].replace("query_", ""),
        #     embedding_dim=int(name_parts[2]),
        # )
        # embedding_component = EmbeddingsComponent(MODEL_PATH)
        load_component = LoadEmbeddingComponent(
            save_dir, embedding_prefix="_".join(name_parts[:2])
        )
        attention_model_path = ckpt_root_dir / "attention_model" / f"{exp_name}.pt"

        attention_only_component = AttentionComponent(
            log_dir=log_dir,
            ckpt_dir=ckpt_root_dir / "attention_model",
            num_epochs=5,
            attention_model_type=name_parts[4],
            embedding_dim=int(name_parts[2]),
            learning_rate=-1 if len(name_parts) == 5 else float(name_parts[-1]),
            exp_name=exp_name,
            attention_model_path=attention_model_path
            if attention_model_path.exists()
            else None,
            # max_neg_ratio=1 / 5,
            rng=rng,
        )

        train_pipeline = Pipeline(
            "e5_title_train_pipeline",
            [
                ("init_transform", transform_component),
                # ("load_title_component", load_title_component),
                # ("fake_class_component", fake_class_eval_component),
                ("load_embedding", load_component),
                # ("model_embed", embedding_component),
                # ("classification", classification_component),
                # ("attention", attention_component),
                ("only_attention", attention_only_component),
                # ("new_attention", new_attention),
                # ("reduce_attenion", new_reduce_attention),
            ],
            use_cache=False,
        )
        # exp_name = exp_name + "_zs_vi"
        if exp_name in prev_exps:
            continue
        print(exp_name)

        if (name_parts[4] == "Mean_model") or attention_model_path.exists():
            context_dict, val_context_dict = train_pipeline.transform(
                context_dict={
                    "news_dataset": NewsDataset.MINDsmall_train,
                    "behaviors": train_behaviors,
                    "embedding_prefix": "_".join(name_parts[:2]),
                    **train_news_feat_dict,
                },
                val_context_dict={
                    "news_dataset": NewsDataset.MINDsmall_dev,
                    "behaviors": val_behaviors,
                    "embedding_prefix": "_".join(name_parts[:2]),
                    **val_news_feat_dict,
                },
            )
        else:
            context_dict, val_context_dict = train_pipeline.train(
                context_dict={
                    "news_dataset": NewsDataset.MINDsmall_train,
                    "behaviors": train_behaviors,
                    # "embedding_prefix": "_".join(name_parts[:2]),
                    **train_news_feat_dict,
                },
                val_context_dict={
                    "news_dataset": NewsDataset.MINDsmall_dev,
                    "behaviors": val_behaviors,
                    # "embedding_prefix": "_".join(name_parts[:2]),
                    **val_news_feat_dict,
                },
            )
        context_dict["train_time"] = -1
        context_dict["eval_time"] = -1
        if val_context_dict:
            val_context_dict["eval_time"] = -1
        if (log_dir / "train_times.json").exists():
            with open(log_dir / "train_times.json") as f:
                train_time_dict = json.load(f)
                if train_time_dict["exp_name"] == exp_name:
                    context_dict["train_time"] = train_time_dict["avg_train_time"]
                    context_dict["eval_time"] = train_time_dict["avg_train_eval_time"]
                    if val_context_dict:
                        val_context_dict["eval_time"] = train_time_dict[
                            "avg_val_eval_time"
                        ]
        if context_dict["eval_time"] < 0:
            with open(log_dir / "val_times.json") as f:
                for i, line in enumerate(f.readlines()):
                    if i == 0:
                        context_dict["eval_time"] = json.loads(line)["val_time"]
                    elif (i == 1) and val_context_dict:
                        val_context_dict["eval_time"] = json.loads(line)["val_time"]

        # context_dict["scores"][
        #     context_dict["baseline_scores"] < 0
        # ] = -1  # This is for fake news filter
        context_dict["grouped_scores"] = rank_group_preds(
            context_dict["scores"], context_dict["impression_len_list"]
        )
        context_dict["grouped_pred_scores"] = group_items(
            context_dict["scores"], context_dict["impression_len_list"]
        )
        context_dict["flat_labels"] = np.concat(context_dict["labels"])

        precision, recall, thresholds = precision_recall_curve(
            context_dict["flat_labels"], context_dict["scores"]
        )
        f1 = 2 * (precision * recall) / (precision + recall + 1e-10)
        best_threshold = thresholds[np.nanargmax(f1)]

        context_dict["flat_bin_preds"] = np.where(
            context_dict["scores"] >= best_threshold, 1, 0
        )
        context_dict["grouped_bin_preds"] = group_items(
            context_dict["flat_bin_preds"], context_dict["impression_len_list"]
        )

        context_dict["flat_news_indices"] = np.concat(
            context_dict["news_impression_index"]
        )
        context_dict["flat_news_preds"] = context_dict["scores"][
            context_dict["flat_news_indices"]
        ]
        context_dict["flat_news_bin_preds"] = context_dict["flat_bin_preds"][
            context_dict["flat_news_indices"]
        ]
        context_dict["grouped_news_bin_preds"] = group_items(
            context_dict["flat_news_bin_preds"],
            context_dict["news_impression_len_list"],
        )
        context_dict["grouped_news_scores"] = rank_group_preds(
            context_dict["flat_news_preds"], context_dict["news_impression_len_list"]
        )
        context_dict["news_labels"] = group_items(
            context_dict["flat_labels"], context_dict["news_impression_len_list"]
        )

        train_scores = score(context_dict["grouped_scores"], context_dict["labels"])
        train_flat_scores = score_flat(
            context_dict["scores"],
            context_dict["flat_bin_preds"],
            context_dict["flat_labels"],
            len(context_dict["grouped_scores"]),
        )
        train_bin_scores = score_bin_rank(
            context_dict["grouped_bin_preds"], context_dict["labels"]
        )
        train_news_scores = score(
            context_dict["grouped_news_scores"], context_dict["news_labels"]
        )
        train_news_bin_scores = score_bin_rank(
            context_dict["grouped_news_bin_preds"], context_dict["news_labels"]
        )

        assert val_context_dict
        # val_context_dict["scores"][
        #     val_context_dict["baseline_scores"] < 0
        # ] = -1  # This is for fake news filter
        val_context_dict["grouped_scores"] = rank_group_preds(
            val_context_dict["scores"], val_context_dict["impression_len_list"]
        )
        val_context_dict["grouped_pred_scores"] = group_items(
            val_context_dict["scores"], val_context_dict["impression_len_list"]
        )
        val_context_dict["flat_labels"] = np.concat(val_context_dict["labels"])
        val_context_dict["flat_bin_preds"] = np.where(
            val_context_dict["scores"] >= best_threshold, 1, 0
        )
        val_context_dict["grouped_bin_preds"] = group_items(
            val_context_dict["flat_bin_preds"], val_context_dict["impression_len_list"]
        )

        val_context_dict["flat_news_indices"] = np.concat(
            val_context_dict["news_impression_index"]
        )
        val_context_dict["flat_news_preds"] = val_context_dict["scores"][
            val_context_dict["flat_news_indices"]
        ]
        val_context_dict["flat_news_bin_preds"] = val_context_dict["flat_bin_preds"][
            val_context_dict["flat_news_indices"]
        ]
        val_context_dict["grouped_news_bin_preds"] = group_items(
            val_context_dict["flat_news_bin_preds"],
            val_context_dict["news_impression_len_list"],
        )
        val_context_dict["grouped_news_scores"] = rank_group_preds(
            val_context_dict["flat_news_preds"],
            val_context_dict["news_impression_len_list"],
        )
        val_context_dict["news_labels"] = group_items(
            val_context_dict["flat_labels"],
            val_context_dict["news_impression_len_list"],
        )

        val_scores = score(
            val_context_dict["grouped_scores"], val_context_dict["labels"]
        )
        val_flat_scores = score_flat(
            val_context_dict["scores"],
            val_context_dict["flat_bin_preds"],
            val_context_dict["flat_labels"],
            len(val_context_dict["grouped_scores"]),
        )
        val_bin_scores = score_bin_rank(
            val_context_dict["grouped_bin_preds"], val_context_dict["labels"]
        )
        val_news_scores = score(
            val_context_dict["grouped_news_scores"], val_context_dict["news_labels"]
        )
        val_news_bin_scores = score_bin_rank(
            val_context_dict["grouped_news_bin_preds"], val_context_dict["news_labels"]
        )

        with open(log_dir / "final_scores.jsonl", "a") as f:
            f.write(
                json.dumps(
                    {
                        "timestamp": datetime.now().isoformat(),
                        "exp_name": exp_name,
                        "train_scores": train_scores,
                        "train_bin_scores": train_bin_scores,
                        "train_flat_scores": train_flat_scores,
                        "train_news_scores": train_news_scores,
                        "train_news_bin_scores": train_news_bin_scores,
                        "val_scores": val_scores,
                        "val_bin_scores": val_bin_scores,
                        "val_flat_scores": val_flat_scores,
                        "val_news_scores": val_news_scores,
                        "val_news_bin_scores": val_news_bin_scores,
                    }
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
