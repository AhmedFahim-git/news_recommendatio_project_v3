import os
from pathlib import Path

import numpy as np
import torch

from news_rec_utils.components import (
    FakeClassificationEvalComponent,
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

    # exp_list_df = pd.read_csv("exp_list.csv")
    for emb_dim in [1024, 2560, 3072, 4096]:
        os.environ["MyFlag"] = "0"

        rng = np.random.default_rng(1234)
        train_behaviors, train_news_feat_dict = load_dataset(
            data_dir, NewsDataset.MINDsmall_train, random_state=rng
        )
        val_behaviors, val_news_feat_dict = load_dataset(
            data_dir, NewsDataset.MINDsmall_dev, random_state=rng
        )

        transform_component = TransformData()
        fake_component = FakeClassificationEvalComponent(
            # str(emb_dim),
            "multilingual_e5_large_instruct",
            emb_dim,
        )

        train_pipeline = Pipeline(
            "e5_title_train_pipeline",
            [
                ("init_transform", transform_component),
                ("fake", fake_component),
            ],
            use_cache=False,
        )
        print(emb_dim)

        context_dict, val_context_dict = train_pipeline.transform(
            context_dict={
                "news_dataset": NewsDataset.MINDsmall_train,
                "behaviors": train_behaviors,
                "embedding_prefix": "_",
                "news_embeddings": torch.rand((51282, emb_dim)),
                "query_news_embeddings": torch.rand((51282, emb_dim)),
                **train_news_feat_dict,
            },
            val_context_dict={
                "news_dataset": NewsDataset.MINDsmall_dev,
                "behaviors": val_behaviors,
                "embedding_prefix": "_",
                "news_embeddings": torch.rand((42416, emb_dim)),
                "query_news_embeddings": torch.rand((42416, emb_dim)),
                **val_news_feat_dict,
            },
        )


if __name__ == "__main__":
    main()
