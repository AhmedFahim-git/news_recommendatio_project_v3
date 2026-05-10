import pandas as pd

from news_rec_utils.components import EmbeddingsComponent

# import torch
# from vllm import LLM

embed_model_list = [
    # "intfloat/multilingual-e5-large-instruct",
    # "intfloat/e5-mistral-7b-instruct",
    # "BAAI/bge-large-en-v1.5",
    # "Qwen/Qwen3-Embedding-8B",
    # "Qwen/Qwen3-Embedding-4B",
    # "Qwen/Qwen3-Embedding-0.6B",
    # "avsolatorio/GIST-large-Embedding-v0",
    # "WhereIsAI/UAE-Large-V1",
    # "mixedbread-ai/mxbai-embed-large-v1"
    "nvidia/NV-Embed-v2",
]

languages = [
    "en",
]

variations = [
    "Title",
    # "Title_Cat",
    # "Title_Cat_Abstract"
]

for model in embed_model_list:
    # llm = LLM(model=model, runner="pooling", max_model_len=600)
    for i in languages:
        for variation in variations:
            df = pd.read_csv(f"data/{i}/{variation}.csv")
            df["news_text"] = (
                "Instruct: Given a news article that the user has read, retrieve news articles that the user would also read \nQuery: "
                + df["news_text"]
            )
            # cache_dir = Path.home() / ".cache" / "huggingface"
            # shutil.rmtree(cache_dir, ignore_errors=True)
            news_text_dict = {i: v for i, v in enumerate(df["news_text"])}
            emb_comp = EmbeddingsComponent(model)
            emb_comp.transform(
                {
                    "news_list": list(range(len(news_text_dict))),
                    "news_text_dict": news_text_dict,
                }
            )
            # res = llm.embed(df["news_text"].to_list(), truncate_prompt_tokens=500)
            # embeds = []
            # for j in res:
            #     embeds.append(j.outputs.embedding)
            # embs = torch.tensor(embeds, dtype=torch.float32)
            # file_name = model.split("/")[-1].replace("-", "_") + "_" + variation.lower()
            # # torch.save(embs, f"data/{i}/{file_name}.pt")
            #
            # Path("my_outputs", i).mkdir(parents=True, exist_ok=True)
            # torch.save(embs, f"my_outputs/{i}/{file_name}.pt")
