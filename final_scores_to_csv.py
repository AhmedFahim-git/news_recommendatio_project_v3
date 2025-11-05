import json
from collections import defaultdict
import pandas as pd

res_dict = defaultdict(list)

metrics = ["auc", "mrr", "ndcg5", "ndcg10", "num_samples"]

with open("logs/final_scores.jsonl") as f:
    for line in f.readlines():
        loaded_res = json.loads(line)
        res_dict["timestamp"].append(loaded_res["timestamp"])
        res_dict["exp_nam"].append(loaded_res["exp_name"])
        for split in ["train", "val"]:
            for metric in metrics:
                res_dict[f"{split}_{metric}"].append(loaded_res[f"{split}_scores"][metric])

res_df = pd.DataFrame(res_dict)
res_df.to_csv("logs/final_scores.csv", index=False)
