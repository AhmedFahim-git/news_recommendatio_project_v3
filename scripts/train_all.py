import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from news_rec_utils.components import (
    AttentionComponent,
    LoadEmbeddingComponent,
    TransformData,
)
from news_rec_utils.config import NewsDataset
from news_rec_utils.data_utils import load_dataset
from news_rec_utils.evaluation import score
from news_rec_utils.pipeline import Pipeline


def main():
    data_dir = Path("data")
    log_dir = Path("logs")
    ckpt_root_dir = Path("models")
    save_dir = Path("embeddings")

    exp_list_df = pd.read_csv("exp_list.csv")
    for _, data in exp_list_df.iterrows():
        exp_name = data["ID"]
        name_parts = exp_name.split("::")
        exp_name = exp_name + "_Classification"

        # exp_name = "Qwen/Qwen3-Embedding-8B_title_50_EOS_Query_Query_Attention Poolingv5_MarginRankingLoss"

        rng = np.random.default_rng(1234)
        train_behaviors, train_news_feat_dict = load_dataset(
            data_dir, NewsDataset.MINDsmall_train, random_state=rng
        )
        val_behaviors, val_news_feat_dict = load_dataset(
            data_dir, NewsDataset.MINDsmall_dev, random_state=rng
        )

        transform_component = TransformData()
        # embedding_component = EmbeddingsComponent(MODEL_PATH)
        load_component = LoadEmbeddingComponent(save_dir)

        attention_only_component = AttentionComponent(
            log_dir=log_dir,
            ckpt_dir=ckpt_root_dir / "attention_model",
            num_epochs=5,
            attention_model_type=name_parts[4],
            embedding_dim=int(name_parts[2]),
            learning_rate=-1 if len(name_parts) == 5 else float(name_parts[-1]),
            exp_name=exp_name,
            # max_neg_ratio=1 / 5,
            rng=rng,
        )

        train_pipeline = Pipeline(
            "e5_title_train_pipeline",
            [
                ("init_transform", transform_component),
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
        if name_parts[4] == "Mean_model":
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

        train_scores = score(context_dict["grouped_scores"], context_dict["labels"])
        assert val_context_dict
        val_scores = score(
            val_context_dict["grouped_scores"], val_context_dict["labels"]
        )

        with open(log_dir / "final_scores.jsonl", "a") as f:
            f.write(
                json.dumps(
                    {
                        "timestamp": datetime.now().isoformat(),
                        "exp_name": exp_name,
                        "train_scores": train_scores,
                        "val_scores": val_scores,
                    }
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
