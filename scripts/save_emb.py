from pathlib import Path
from datetime import datetime
import json
import numpy as np
import torch
import pandas as pd
from news_rec_utils.pipeline import Pipeline
from news_rec_utils.components import (
    TransformData,
    EmbeddingsComponent,
    SaveEmbeddingComponent,
    LoadEmbeddingComponent,
    # ClassificationComponent,
    # AttentionWeightComponent,
    # AttentionComponent,
)
from news_rec_utils.data_model_helper import get_embeddings
from news_rec_utils.config import MODEL_PATH, NewsDataset
from news_rec_utils.data_utils import load_dataset
from news_rec_utils.evaluation import score


def main():
    data_dir = Path("data")
    # data_dir = Path("/content/drive/MyDrive/MIND_dataset")
    # log_dir = Path("logs")
    save_dir = Path("embeddings")
    # save_dir = Path("/content/drive/MyDrive/embeddings")
    exp_name = "ranking_loss_attn"
    emb_use = "title_cat_abstract"

    rng = np.random.default_rng(1234)
    train_news = pd.read_parquet(
        data_dir / "processed" / NewsDataset.MINDsmall_train.value / "news_text.parquet"
    )
    val_news = pd.read_parquet(
        data_dir / "processed" / NewsDataset.MINDsmall_dev.value / "news_text.parquet"
    )
    print("train_news shape", len(train_news))
    print("val_news shape", len(val_news))

    combined_news = pd.concat(
        [train_news[["NewsID", "news_text"]], val_news[["NewsID", "news_text"]]],
        ignore_index=True,
    ).drop_duplicates(ignore_index=True)

    embeddings = get_embeddings(
        MODEL_PATH,
        combined_news["NewsID"].tolist(),
        combined_news.set_index("NewsID")["news_text"].to_dict(),
    )
    path_name = (
        MODEL_PATH.split("/")[-1].replace("-", "_").replace(".", "_") + "_" + emb_use
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    if len(embeddings) == 2:
        torch.save(embeddings[0], save_dir / f"query_{path_name}.pt")
        torch.save(embeddings[1], save_dir / f"{path_name}.pt")
    else:
        torch.save(embeddings, f"{path_name}.pt")

    combined_news.to_csv(save_dir / f"{path_name}.csv", index=False)

    # recombined_news = pd.read_csv(save_dir / f"{path_name}.csv")
    # recombined_news["id_num"] = range(len(recombined_news))
    # news_id_dict = recombined_news.set_index("NewsID")["id_num"].to_dict()
    # train_news["rev_id"] = train_news["NewsID"].map(news_id_dict)
    # val_news["rev_id"] = val_news["NewsID"].map(news_id_dict)
    # if (save_dir / f"query_{path_name}.pt").exists():
    #     q_emb = torch.load(save_dir / f"query_{path_name}.pt", weights_only=True)
    #     print("Train query emb shape", q_emb[train_news["rev_id"].tolist()].shape)
    #     print("Val query emb shape", q_emb[val_news["rev_id"].tolist()].shape)
    # reg_emb = torch.load(save_dir / f"{path_name}.pt", weights_only=True)
    # print("Train normal emb shape", reg_emb[train_news["rev_id"].tolist()].shape)
    # print("Val normal emb shape", reg_emb[val_news["rev_id"].tolist()].shape)

    # train_behaviors, train_news_feat_dict = load_dataset(
    #     data_dir, NewsDataset.MINDsmall_train, random_state=rng
    # )
    # val_behaviors, val_news_feat_dict = load_dataset(
    #     data_dir, NewsDataset.MINDsmall_dev, random_state=rng
    # )

    # transform_component = TransformData()
    # embedding_component = EmbeddingsComponent(MODEL_PATH)

    # save_component = SaveEmbeddingComponent(save_dir)
    # load_component = LoadEmbeddingComponent(save_dir)

    # save_pipeline = Pipeline(
    #     "e5_title_abstract_pipeline",
    #     [
    #         ("init_transform", transform_component),
    # ("model_embed", embedding_component),
    # ("save_embedding", save_component),
    # ("classification", classification_component),
    # ("attention", attention_component),
    # ("only_attention", attention_only_component),
    #     ],
    # )

    # load_pipeline = Pipeline(
    #     "gte_large_small_je",
    #     [("init_transform", transform_component), ("load_embedding", load_component)],
    #     use_cache=False
    # )

    # context_dict, val_context_dict = save_pipeline.transform(
    #     context_dict={
    #         "news_dataset": NewsDataset.MINDsmall_train,
    #         "behaviors": train_behaviors,
    #         **train_news_feat_dict,
    #     },
    #     val_context_dict={
    #         "news_dataset": NewsDataset.MINDsmall_dev,
    #         "behaviors": val_behaviors,
    #         **val_news_feat_dict,
    #     },
    # )
    # context_dict, val_context_dict = load_pipeline.transform(
    #     context_dict={
    #         "news_dataset": NewsDataset.MINDsmall_train,
    #         "behaviors": train_behaviors,
    #         **train_news_feat_dict,
    #     },
    #     val_context_dict={
    #         "news_dataset": NewsDataset.MINDsmall_dev,
    #         "behaviors": val_behaviors,
    #         **val_news_feat_dict,
    #     },
    # )

    # assert val_context_dict
    # print(context_dict["news_embeddings"].shape)
    # print(val_context_dict["news_embeddings"].shape)

    # train_scores = score(context_dict["grouped_scores"], context_dict["labels"])
    # val_scores = score(val_context_dict["grouped_scores"], val_context_dict["labels"])

    # with open(log_dir / "final_scores.jsonl", "a") as f:
    #     f.write(
    #         json.dumps(
    #             {
    #                 "timestamp": datetime.now().isoformat(),
    #                 "exp_name": exp_name,
    #                 "train_scores": train_scores,
    #                 "val_scores": val_scores,
    #             }
    #         )
    #         + "\n"
    #     )


if __name__ == "__main__":
    main()
