import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from news_rec_utils.components import (
    AttentionComponent,
    TransformData,
)
from news_rec_utils.config import NewsDataset
from news_rec_utils.data_utils import load_dataset
from news_rec_utils.pipeline import Pipeline


def main():
    data_dir = Path("data")
    log_dir = Path("logs")
    ckpt_root_dir = Path("models")
    # save_dir = Path("embeddings")
    # save_dir = Path("data/zh")

    # if (log_dir / "final_scores.jsonl").exists():
    #     with open(log_dir / "final_scores.jsonl") as f:
    #         prev_exps = set([json.loads(line)["exp_name"] for line in f])
    # else:
    #     prev_exps = set()

    exp_list_df = pd.read_csv("exp_list.csv")
    for _, data in exp_list_df.iterrows():
        exp_name = data["ID"]
        name_parts = exp_name.split("::")
        os.environ["MyFlag"] = "1"
        with open(log_dir / "val_times.json", "w") as f:
            f.write("")
        if (log_dir / "train_times.json").exists():
            os.remove(log_dir / "train_times.json")

        # exp_name = "Qwen/Qwen3-Embedding-8B_title_50_EOS_Query_Query_Attention Poolingv5_MarginRankingLoss"

        exp_name = exp_name + "_time"  # For fs lang

        rng = np.random.default_rng(1234)
        train_behaviors, train_news_feat_dict = load_dataset(
            data_dir, NewsDataset.MINDsmall_train, random_state=rng
        )
        val_behaviors, val_news_feat_dict = load_dataset(
            data_dir, NewsDataset.MINDsmall_dev, random_state=rng
        )

        transform_component = TransformData()
        attention_model_path = ckpt_root_dir / "attention_model" / f"{exp_name}.pt"

        attention_only_component = AttentionComponent(
            log_dir=log_dir,
            # ckpt_dir=ckpt_root_dir / "attention_model",
            num_epochs=1,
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
                ("only_attention", attention_only_component),
            ],
            use_cache=False,
        )
        print(exp_name)

        if name_parts[4] == "Mean_model":
            context_dict, val_context_dict = train_pipeline.transform(
                context_dict={
                    "news_dataset": NewsDataset.MINDsmall_train,
                    "behaviors": train_behaviors,
                    "embedding_prefix": "_".join(name_parts[:2]),
                    "news_embeddings": torch.rand((51282, int(name_parts[2]))),
                    "query_news_embeddings": torch.rand((51282, int(name_parts[2]))),
                    **train_news_feat_dict,
                },
                val_context_dict={
                    "news_dataset": NewsDataset.MINDsmall_dev,
                    "behaviors": val_behaviors,
                    "embedding_prefix": "_".join(name_parts[:2]),
                    "news_embeddings": torch.rand((42416, int(name_parts[2]))),
                    "query_news_embeddings": torch.rand((42416, int(name_parts[2]))),
                    **val_news_feat_dict,
                },
            )
        else:
            context_dict, val_context_dict = train_pipeline.train(
                context_dict={
                    "news_dataset": NewsDataset.MINDsmall_train,
                    "behaviors": train_behaviors,
                    "news_embeddings": torch.rand((51282, int(name_parts[2]))),
                    "query_news_embeddings": torch.rand((51282, int(name_parts[2]))),
                    # "embedding_prefix": "_".join(name_parts[:2]),
                    **train_news_feat_dict,
                },
                val_context_dict={
                    "news_dataset": NewsDataset.MINDsmall_dev,
                    "behaviors": val_behaviors,
                    "news_embeddings": torch.rand((42416, int(name_parts[2]))),
                    "query_news_embeddings": torch.rand((42416, int(name_parts[2]))),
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
                    # context_dict["eval_time"] = train_time_dict["avg_train_eval_time"]
                    # if val_context_dict:
                    #     val_context_dict["eval_time"] = train_time_dict[
                    #         "avg_val_eval_time"
                    #     ]
        if context_dict["eval_time"] < 0:
            with open(log_dir / "val_times.json") as f:
                for i, line in enumerate(f.readlines()):
                    if i == 0:
                        context_dict["eval_time"] = json.loads(line)["val_time"]
                    elif (i == 1) and val_context_dict:
                        val_context_dict["eval_time"] = json.loads(line)["val_time"]
        assert val_context_dict
        with open(log_dir / "final_scores_time.jsonl", "a") as f:
            f.write(
                json.dumps(
                    {
                        "timestamp": datetime.now().isoformat(),
                        "exp_name": exp_name,
                        "train_time": context_dict["train_time"],
                        "train_eval_time": context_dict["eval_time"],
                        "val_eval_time": val_context_dict["eval_time"],
                    }
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
