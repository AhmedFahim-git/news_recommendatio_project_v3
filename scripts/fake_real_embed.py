from pathlib import Path

import pandas as pd
import torch
from vllm import LLM

embed_model_list = [
    # "intfloat/multilingual-e5-large-instruct",
    # "intfloat/e5-mistral-7b-instruct",
    # "BAAI/bge-m3",
    "BAAI/bge-large-en-v1.5",
    # "Qwen/Qwen3-Embedding-8B",
    # "Qwen/Qwen3-Embedding-4B",
    # "Qwen/Qwen3-Embedding-0.6B",
    # "nvidia/NV-Embed-v2",
    # "avsolatorio/GIST-large-Embedding-v0",
    # "WhereIsAI/UAE-Large-V1",
    # "mixedbread-ai/mxbai-embed-large-v1"
]


def make_text_columns(input_df: pd.DataFrame) -> pd.DataFrame:
    input_df = input_df.copy()
    input_df["title_text"] = input_df.apply(
        # lambda x: "Instruct: Given a news article that the user has read, retrieve news articles that the user would also read \nQuery: "
        # + f"News Title: {x['title']}",
        lambda x: f"News Title: {x['title']}",
        axis=1,
    )
    input_df["title_cat_text"] = input_df.apply(
        lambda x: f"News Title: {x['title']}\nCategory: {x['subject']}", axis=1
    )
    input_df["title_cat_abstract_text"] = input_df.apply(
        lambda x: f"News Title: {x['title']}\nCategory: {x['subject']}\nAbstract: {x['text']}",
        axis=1,
    )
    return input_df


def get_embeddings(in_llm, texts: pd.Series) -> torch.Tensor:
    res = in_llm.embed(
        texts.tolist(),
        # truncate_prompt_tokens=500
    )
    embeds = []
    for i in res:
        embeds.append(i.outputs.embedding)
    return torch.tensor(embeds, dtype=torch.float32)


def save_embeds(
    in_llm,
    input_df: pd.DataFrame,
    save_name: str,
    save_parts: list[str] = [
        "title",
    ],
):
    for part in save_parts:
        embeds = get_embeddings(in_llm, input_df[part + "_text"])
        torch.save(embeds, Path("fake_real_embed", f"{save_name}_{part}.pt"))


def main():
    for model in embed_model_list:
        model_str_part = model.split("/")[-1].replace(".", "_").replace("-", "_")
        if not Path("fake_real_embed", model_str_part + "_fake_title.pt").exists():
            real = pd.read_csv("News _dataset/True.csv")
            fake = pd.read_csv("News _dataset/Fake.csv")
            real = make_text_columns(real)
            fake = make_text_columns(fake)

            llm = LLM(
                model=model,
                runner="pooling",
                # cpu_offload_gb=2,
                max_model_len=500,
            )

            save_embeds(llm, real, model_str_part + "_real")
            save_embeds(llm, fake, model_str_part + "_fake")


if __name__ == "__main__":
    main()
