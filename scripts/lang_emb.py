from pathlib import Path

import pandas as pd
import torch
from vllm import LLM

embed_model_list = ["Qwen/Qwen3-Embedding-8B"]

languages = ["zh", "tr", "vi"]

variations = ["Title", "Title_Cat", "Title_Cat_Abstract"]

for model in embed_model_list:
    llm = LLM(model=model, runner="pooling", max_model_len=600)
    for i in languages:
        for variation in variations:
            df = pd.read_csv(f"data/{i}/{variation}.csv")
            df["news_text"] = (
                "Instruct: Given a news article that the user has read, retrieve news articles that the user would also read \nQuery: "
                + df["news_text"]
            )
            res = llm.embed(df["news_text"].to_list(), truncate_prompt_tokens=500)
            embeds = []
            for j in res:
                embeds.append(j.outputs.embedding)
            embs = torch.tensor(embeds, dtype=torch.float32)
            file_name = model.split("/")[-1].replace("-", "_") + "_" + variation.lower()
            # torch.save(embs, f"data/{i}/{file_name}.pt")

            Path("my_outputs", i).mkdir(parents=True, exist_ok=True)
            torch.save(embs, f"my_outputs/{i}/{file_name}.pt")
