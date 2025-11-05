import os
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from news_rec_utils.components import TransformData
from news_rec_utils.config import NewsDataset
from news_rec_utils.data_utils import load_dataset

data_dir = Path("data")

rng = np.random.default_rng(1234)

train_behaviors, train_news_feat_dict = load_dataset(
    data_dir, NewsDataset.MINDsmall_train, random_state=rng
)
context_dict = TransformData().transform(
    context_dict={
        "news_dataset": NewsDataset.MINDsmall_train,
        "behaviors": train_behaviors,
        **train_news_feat_dict,
    }
)

val_behaviors, val_news_feat_dict = load_dataset(
    data_dir, NewsDataset.MINDsmall_dev, random_state=rng
)
val_context_dict = TransformData().transform(
    context_dict={
        "news_dataset": NewsDataset.MINDsmall_dev,
        "behaviors": val_behaviors,
        **val_news_feat_dict,
    }
)

for item in glob("base_embeddings/*.csv"):
    base = item.split("/")[-1][:-4]
    # if ("gte" not in base) and ("bge" not in base):
    #     continue
    # base_emb = "base_embeddings/" + base + ".pt"
    query_emb = "base_embeddings/query_" + base + ".pt"
    # query_mine = "base_embeddings/query_mine_" + base + ".pt"
    print(item)
    # print("base emb", base_emb, os.path.exists(base_emb))
    print("query_emb", query_emb, os.path.exists(query_emb))

    recombined_news = pd.read_csv(item)
    recombined_news["id_num"] = range(len(recombined_news))
    news_id_dict = recombined_news.set_index("NewsID")["id_num"].to_dict()

    train_rev_ind = [news_id_dict[i] for i in context_dict["news_list"]]
    val_rev_ind = [news_id_dict[i] for i in val_context_dict["news_list"]]

    # base_emb_tensor = torch.load(base_emb, weights_only=True)
    query_emb_tensor = torch.load(query_emb, weights_only=True)
    # if os.path.exists(query_mine):
    #     print(query_mine)
    #     query_mine_emb = torch.load(query_mine, weights_only=True)
    #     torch.save(
    #         query_mine_emb[train_rev_ind],
    #         "embeddings/query_mine_" + base + "_MINDsmall_train.pt",
    #     )
    #     torch.save(
    #         query_mine_emb[val_rev_ind],
    #         "embeddings/query_mine_" + base + "_MINDsmall_dev.pt",
    #     )

    # torch.save(
    #     base_emb_tensor[train_rev_ind], "embeddings/" + base + "_MINDsmall_train.pt"
    # )
    torch.save(
        query_emb_tensor[train_rev_ind],
        "embeddings/query_" + base + "_MINDsmall_train.pt",
    )

    # torch.save(base_emb_tensor[val_rev_ind], "embeddings/" + base + "_MINDsmall_dev.pt")
    torch.save(
        query_emb_tensor[val_rev_ind], "embeddings/query_" + base + "_MINDsmall_dev.pt"
    )
