import pandas as pd

mapping_dict = {
    "Title_Cat_Abstract": lambda x: f"News Title: {x['Title']}\nCategory: {x['Category']}\nSubCategory: {x['SubCategory']}\nAbstract: {x['Abstract']}",
    "Title_Cat": lambda x: f"News Title: {x['Title']}\nCategory: {x['Category']}\nSubCategory: {x['SubCategory']}",
    "Title": lambda x: f"News Title: {x['Title']}",
}

languages = ["zh", "tr", "vi"]

dev_news_df = pd.read_parquet("data/processed/MINDsmall_dev/news_text.parquet")
train_news_df = pd.read_parquet("data/processed/MINDsmall_train/news_text.parquet")

combined_news = pd.concat([dev_news_df, train_news_df]).drop_duplicates(
    ignore_index=True, subset=["NewsID"]
)
for i in languages:
    dev_ln_df = pd.read_csv(f"data/{i}/dev_news.tsv", sep="\t").set_index("nid")
    train_ln_df = pd.read_csv(f"data/{i}/train_news.tsv", sep="\t").set_index("nid")
    title_map = dev_ln_df["title"].to_dict()
    title_map.update(train_ln_df["title"].to_dict())

    abstract_map = dev_ln_df["abstract"].to_dict()
    abstract_map.update(train_ln_df["abstract"].to_dict())

    combined_news["Title"] = combined_news["NewsID"].map(title_map)
    combined_news["Abstract"] = combined_news["NewsID"].map(abstract_map)

    for k, v in mapping_dict.items():
        combined_news["news_text"] = combined_news.apply(v, axis=1)
        combined_news.to_csv(f"data/{i}/{k}.csv", index=False)
