import json
import time
from collections import defaultdict
from glob import glob
from pathlib import Path

import pandas as pd
import tiktoken
import torch
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()

languages = ["zh", "tr", "vi"]
variations = ["Title", "Title_Cat", "Title_Cat_Abstract"]


def count_openai_embedding_tokens(text: str) -> int:
    """Counts the number of tokens in a text string for OpenAI embedding models."""
    encoding = tiktoken.get_encoding("cl100k_base")
    num_tokens = len(encoding.encode(text))
    return num_tokens


def make_all_csv():
    df_list = []

    for ln in languages:
        for variation in variations:
            df = pd.read_csv(f"data/{ln}/{variation}.csv")
            df["language"] = ln
            df["variation"] = variation
            df_list.append(df)

    all_df = pd.concat(df_list, ignore_index=True)
    all_df["ID"] = (
        all_df["NewsID"] + "_" + all_df["language"] + "_" + all_df["variation"]
    )

    all_df["num_tokens"] = all_df["news_text"].apply(count_openai_embedding_tokens)

    num_tokens = 0
    num_items = 0
    batch_num = 0
    all_df["batch_num"] = None
    for i, ser in all_df.iterrows():
        num_items += 1
        num_tokens += ser["num_tokens"]
        if (num_items > 50000) or (num_tokens > 3000000):
            num_items = 1
            num_tokens = ser["num_tokens"]
            batch_num += 1
        all_df.loc[i, "batch_num"] = batch_num
    return all_df


if __name__ == "__main__":
    if Path("data/openai/all_sep_v2.csv").exists():
        all_df = pd.read_csv("data/openai/all_sep_v2.csv")
    else:
        all_df = make_all_csv()
        all_df.to_csv("data/openai/all_sep_v2.csv", index=False)
    if not Path("data/openai/10_v2.jsonl").exists():
        for ind, group in all_df.groupby("batch_num"):
            with open(f"data/openai/{ind}_v2.jsonl", "a") as f:
                for _, row in group.iterrows():
                    json.dump(
                        {
                            "custom_id": row["ID"],
                            "method": "POST",
                            "url": "/v1/embeddings",
                            "body": {
                                "model": "text-embedding-3-large",
                                "input": row["news_text"],
                            },
                        },
                        f,
                    )
                    f.write("\n")
    client = OpenAI()
    if not Path("data/openai/batch_files_v2.csv").exists():
        dict_list = defaultdict(list)
        for filename in glob("data/openai/*_v2.jsonl"):
            batch_num = int(filename.split("/")[-1][:-9])
            batch_input_file = client.files.create(
                file=open(filename, "rb"), purpose="batch"
            )
            batch_file_id = batch_input_file.id
            dict_list["batch_num"].append(batch_num)
            dict_list["input_file_id"].append(batch_file_id)
        batch_df = pd.DataFrame(dict_list)
        batch_df["Status"] = "Pending"
        batch_df["output_file_id"] = ""
        batch_df["batch_id"] = ""
        batch_df.to_csv("data/openai/batch_files_v2.csv")
    else:
        batch_df = pd.read_csv("data/openai/batch_files_v2.csv")

    num_done = (batch_df["Status"] == "Done").sum()
    while num_done < len(batch_df):
        num_done = 0
        num_inprogress = 0
        dict_list = defaultdict(list)
        for ind, row in batch_df.iterrows():
            if row["Status"] == "Done":
                num_done += 1
            elif row["Status"] == "In Progress":
                batch = client.batches.retrieve(str(row["batch_id"]))
                if batch.status == "completed":
                    print(f"Completed row {ind}")
                    num_done += 1
                    batch_df.loc[ind, "Status"] = "Done"
                    batch_df.loc[ind, "output_file_id"] = batch.output_file_id
                elif batch.status == "failed":
                    batch = client.batches.create(
                        input_file_id=str(row["input_file_id"]),
                        endpoint="/v1/embeddings",
                        completion_window="24h",
                        metadata={"description": "xMIND embeddings"},
                    )
                    batch_df.loc[ind, "batch_id"] = batch.id
                    num_inprogress += 1
                else:
                    num_inprogress += 1
            elif num_inprogress < 2:
                batch = client.batches.create(
                    input_file_id=str(row["input_file_id"]),
                    endpoint="/v1/embeddings",
                    completion_window="24h",
                    metadata={"description": "xMIND embeddings"},
                )
                batch_df.loc[ind, "Status"] = "In Progress"
                batch_df.loc[ind, "batch_id"] = batch.id
                num_inprogress += 1
        batch_df.to_csv("data/openai/batch_files_v2.csv", index=False)
        time.sleep(3600)
    prev_dfs = []
    # i = 0
    for batch_id in tqdm(batch_df["batch_id"], desc="Retrieving output files"):
        # file_response = client.files.content(out_file_id, timeout=None)
        result_dict = defaultdict(list)
        with open(f"data/openai/{batch_id}_output.jsonl") as file_response:
            for line in file_response:
                row = json.loads(line)
                result_dict["ID"].append(row["custom_id"])
                result_dict["embedding"].append(
                    row["response"]["body"]["data"][0]["embedding"]
                )

        result_df = pd.DataFrame(result_dict)
        del result_dict
        result_df[["NewsID", "language", "variation"]] = result_df["ID"].str.split(
            "_", n=2, expand=True
        )
        result_df = pd.concat([*prev_dfs, result_df], ignore_index=True)
        prev_dfs = []
        for (ln, vr), group in result_df.groupby(["language", "variation"]):
            if len(group) == 65238:
                assert group["ID"].nunique() == 65238, (
                    "There must not be any duplicate IDs"
                )
                group = all_df[["ID"]].merge(group, on=["ID"], validate="one_to_one")
                torch.save(
                    torch.tensor(group["embedding"], dtype=torch.float32),
                    f"data/{ln}/OpenAI_Embedding_{vr.lower()}.pt",
                )
            else:
                prev_dfs.append(group)
        del result_df
    assert len(prev_dfs) == 0, "All prev dfs should be used up"


# print(all_df["num_tokens"].sum())

# print(all_df.shape)
# print(all_df.columns)
# print(all_df.head())
