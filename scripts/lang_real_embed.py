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

languages = ["zh", "tr", "vi"]
inp = ["Title", "Title_Cat", "Title_Cat_Abstract"]
model_name = "query_Qwen3_Embedding_8B"

for i in languages:
    for j in inp:
        emb = torch.load(f"data/{i}/{model_name}_{j.lower()}.pt")
        recombined_news = pd.read_csv(f"data/{i}/{j}.csv")
        recombined_news["id_num"] = range(len(recombined_news))
        news_id_dict = recombined_news.set_index("NewsID")["id_num"].to_dict()

        train_rev_ind = [news_id_dict[i] for i in context_dict["news_list"]]
        val_rev_ind = [news_id_dict[i] for i in val_context_dict["news_list"]]

        torch.save(
            emb[train_rev_ind], f"data/{i}/{model_name}_{j.lower()}_MINDsmall_train.pt"
        )
        torch.save(
            emb[val_rev_ind], f"data/{i}/{model_name}_{j.lower()}_MINDsmall_dev.pt"
        )
