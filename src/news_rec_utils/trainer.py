import io
import json
import os
import sqlite3
from datetime import datetime
from functools import partial
from pathlib import Path
from time import time
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from torch.optim.adamw import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from .batch_size_finder import (
    get_attention_attention_train_batch_size,
    get_attention_train_batch_size,
    get_classification_train_batch_size,
)
from .config import DEVICE, NUM_WORKERS
from .data_model_helper import (
    get_classification_baseline_scores,
    get_cos_sim_final_score,
    get_cos_sim_reduce_scores,
    get_cos_sim_scores,
)
from .data_utils import (
    ClassificationTrainDataset,
    FinalAttentionTrainDataset,
    FinalAttentionTrainInfoNCEDataset,
    attention_attention_train_collate_fn,
    final_attention_train_collate_fn,
    final_attention_train_infonce_collate_fn,
    rank_group_preds,
)
from .evaluation import score
from .modeling_utils import WeightedSumModel

load_dotenv()


class ClassificationModelTrainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_embeddings: torch.Tensor,
        train_rev_index: np.ndarray,
        train_impression_len_list: np.ndarray,
        train_labels: np.ndarray,
        val_embeddings: torch.Tensor,
        val_rev_index: np.ndarray,
        val_impression_len_list: np.ndarray,
        val_labels: np.ndarray,
        log_dir: Optional[Path] = None,
        ckpt_dir: Optional[Path] = None,
        exp_name: str = "",
        num_neg_per_pos: int = 5,
        rng: np.random.Generator = np.random.default_rng(1234),
    ):
        self.ckpt_dir = ckpt_dir
        self.log_dir = log_dir
        self.rng = rng
        self.exp_name = exp_name
        self.train_dataset = ClassificationTrainDataset(
            train_embeddings,
            train_rev_index,
            train_impression_len_list,
            train_labels,
            self.rng,
        )
        # self.train_dataset = ClassificationTrainInfoNCEDataset(
        #     train_embeddings,
        #     train_rev_index,
        #     train_impression_len_list,
        #     train_labels,
        #     num_neg_per_pos=num_neg_per_pos,
        #     rng=self.rng,
        # )
        self.train_embeddings = train_embeddings
        self.train_rev_index = train_rev_index
        self.train_impression_len_list = train_impression_len_list
        self.train_labels = train_labels
        self.val_embeddings = val_embeddings
        self.val_rev_index = val_rev_index
        self.val_impression_len_list = val_impression_len_list
        self.val_labels = val_labels

        self.model = model

        self.optimizer = AdamW(self.model.parameters(), lr=1e-5)

        self.train_batch_size = (
            get_classification_train_batch_size(self.model, self.optimizer) // 4
        )

        print(
            f"Batch size for training Classification model is {self.train_batch_size}"
        )

        self.train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            shuffle=True,
            num_workers=NUM_WORKERS,
        )
        self.loss_fn = torch.nn.MarginRankingLoss(2)
        # self.loss_fn = torch.nn.CrossEntropyLoss()
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=2
        )

    def train_one_epoch(self):
        self.model.train()
        losses, counts = [], []
        # for pos_neg_embeds, pos_neg_ind in tqdm(self.train_dataloader):
        for pos_embeds, neg_embeds in tqdm(self.train_dataloader):
            self.optimizer.zero_grad()
            pos_res = self.model(pos_embeds.to(device=DEVICE)).squeeze()
            neg_res = self.model(neg_embeds.to(device=DEVICE)).squeeze()
            loss = self.loss_fn(
                pos_res, neg_res, torch.tensor([1], dtype=torch.int32, device=DEVICE)
            )
            # res = self.model(pos_neg_embeds.to(device=DEVICE)).squeeze()
            # res[pos_neg_ind < 0] += torch.tensor(float("-inf"))
            # loss = self.loss_fn(
            #     res,
            #     torch.zeros(len(pos_neg_embeds), device=DEVICE, dtype=torch.int64),
            # )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
            self.optimizer.step()
            losses.append(loss.item())
            counts.append(len(pos_embeds))
            # counts.append(len(pos_neg_embeds))
        self.optimizer.zero_grad()
        train_epoch_loss = np.dot(losses, counts) / sum(counts)
        return train_epoch_loss

    def train(self, num_epochs: int):
        best_val_score = -np.inf
        for i in range(num_epochs):
            train_epoch_loss = self.train_one_epoch()
            train_eval_score = score(
                rank_group_preds(
                    get_classification_baseline_scores(
                        self.train_embeddings, self.model, self.train_rev_index
                    )["baseline_scores"],
                    self.train_impression_len_list,
                ),
                self.train_labels,
            )
            val_eval_score = score(
                rank_group_preds(
                    get_classification_baseline_scores(
                        self.val_embeddings, self.model, self.val_rev_index
                    )["baseline_scores"],
                    self.val_impression_len_list,
                ),
                self.val_labels,
            )

            print(
                i + 1,
                train_epoch_loss,
                "\nTrain Score:",
                train_eval_score,
                "\nVal Score:",
                val_eval_score,
            )
            if self.log_dir:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                with open(self.log_dir / "train_classification_score.jsonl", "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "timestamp": datetime.now().isoformat(),
                                "exp_name": self.exp_name,
                                "epoch": i + 1,
                                "scores": train_eval_score,
                                "loss": train_epoch_loss,
                            }
                        )
                        + "\n"
                    )
                with open(self.log_dir / "eval_classification_score.jsonl", "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "timestamp": datetime.now().isoformat(),
                                "exp_name": self.exp_name,
                                "epoch": i + 1,
                                "scores": val_eval_score,
                            }
                        )
                        + "\n"
                    )
            mean_val_score = float(np.mean(list(val_eval_score.values())[:-1]))
            self.scheduler.step(mean_val_score)
            if self.ckpt_dir:
                self.ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save(self.model.state_dict(), self.ckpt_dir / f"Epoch_{i + 1}.pt")
                if mean_val_score > best_val_score:
                    best_val_score = mean_val_score
                    torch.save(
                        self.model.state_dict(),
                        self.ckpt_dir / f"Best_model_{self.exp_name}.pt",
                    )
            self.train_dataset.reset()


class AttentionWeightTrainer:
    def __init__(
        self,
        attention_model: torch.nn.Module,
        weight_model: WeightedSumModel,
        train_history_rev_index: np.ndarray,
        train_history_len_list: np.ndarray,
        train_news_rev_index: np.ndarray,
        train_impression_len_list: np.ndarray,
        train_news_embeddings: torch.Tensor,
        train_classification_score: np.ndarray,
        train_labels: np.ndarray,
        val_history_rev_index: np.ndarray,
        val_history_len_list: np.ndarray,
        val_news_rev_index: np.ndarray,
        val_impression_len_list: np.ndarray,
        val_news_embeddings: torch.Tensor,
        val_classification_score: np.ndarray,
        val_labels: np.ndarray,
        log_dir: Optional[Path] = None,
        ckpt_dir: Optional[Path] = None,
        weight_ckpt_dir: Optional[Path] = None,
        exp_name: str = "",
        rng: np.random.Generator = np.random.default_rng(1234),
    ):
        self.rng = rng
        self.log_dir = log_dir
        self.exp_name = exp_name
        self.ckpt_dir = ckpt_dir
        self.weight_ckpt_dir = weight_ckpt_dir
        self.attention_model = attention_model
        self.weight_model = weight_model

        self.optimizer = AdamW(
            list(self.attention_model.parameters())
            + list(self.weight_model.parameters()),
            lr=1e-5,
        )

        self.loss_fn = torch.nn.MarginRankingLoss(2)
        self.train_batch_size = get_attention_train_batch_size(
            self.attention_model, self.optimizer
        )
        print(f"Batch size for training Attention model is {self.train_batch_size}")

        self.train_dataset = FinalAttentionTrainDataset(
            history_rev_index=train_history_rev_index,
            history_len_list=train_history_len_list,
            news_rev_index=train_news_rev_index,
            impression_len_list=train_impression_len_list,
            labels=train_labels,
            batch_size=self.train_batch_size,
            rng=self.rng,
        )
        self.train_news_embedding = train_news_embeddings
        self.train_classification_score = torch.tensor(train_classification_score)

        self.train_eval_score_func = partial(
            get_cos_sim_final_score,
            history_rev_index=train_history_rev_index,
            history_len_list=train_history_len_list,
            news_rev_index=train_news_rev_index,
            impression_len_list=train_impression_len_list,
            news_embeddings=train_news_embeddings,
            classification_score=train_classification_score,
            attention_model=self.attention_model,
            weight_model=self.weight_model,
        )
        self.train_labels = train_labels
        self.train_impression_len_list = train_impression_len_list

        self.val_eval_score_func = partial(
            get_cos_sim_final_score,
            history_rev_index=val_history_rev_index,
            history_len_list=val_history_len_list,
            news_rev_index=val_news_rev_index,
            impression_len_list=val_impression_len_list,
            news_embeddings=val_news_embeddings,
            classification_score=val_classification_score,
            attention_model=self.attention_model,
            weight_model=self.weight_model,
        )
        self.val_labels = val_labels
        self.val_impression_len_list = val_impression_len_list

        self.train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            pin_memory=True,
            num_workers=NUM_WORKERS,
            shuffle=False,
            collate_fn=final_attention_train_collate_fn,
        )

    def _get_val_score(self, res, impression_len_list, labels):
        grouped_preds = rank_group_preds(res, impression_len_list)
        return score(grouped_preds, labels)

    def train_one_epoch(self):
        self.attention_model.train()
        self.weight_model.train()

        losses, counts = [], []
        for (
            history_indices,
            history_attention_mask,
            history_rev_index,
            news_ind_pos_neg,
        ) in tqdm(self.train_dataloader):
            self.optimizer.zero_grad()
            model_input = self.train_news_embedding[
                history_indices
            ] * history_attention_mask.unsqueeze(-1)
            outputs = self.attention_model(
                model_input.to(DEVICE), history_attention_mask.to(DEVICE)
            )

            pos_neg_cos = F.cosine_similarity(
                outputs[history_rev_index.repeat(2).to(DEVICE)],
                self.train_news_embedding[news_ind_pos_neg].to(DEVICE),
            )
            res = self.weight_model(
                pos_neg_cos,
                self.train_classification_score[news_ind_pos_neg].to(DEVICE),
            )
            loss = self.loss_fn(
                *torch.chunk(res, 2),
                torch.tensor([1], device=DEVICE, dtype=torch.float32),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.attention_model.parameters())
                + list(self.weight_model.parameters()),
                max_norm=0.5,
            )
            self.optimizer.step()
            losses.append(loss.item())
            counts.append(len(history_rev_index))
        self.optimizer.zero_grad()
        train_epoch_loss = np.dot(losses, counts) / sum(counts)
        return train_epoch_loss

    def train(
        self,
        num_epochs,
    ):
        best_val_score = -np.inf
        for i in range(num_epochs):
            train_epoch_loss = self.train_one_epoch()
            train_eval_score = self._get_val_score(
                self.train_eval_score_func(),
                self.train_impression_len_list,
                self.train_labels,
            )
            val_eval_score = self._get_val_score(
                self.val_eval_score_func(),
                self.val_impression_len_list,
                self.val_labels,
            )

            print(
                i + 1,
                train_epoch_loss,
                "\nTrain Score:",
                train_eval_score,
                "\nVal Score:",
                val_eval_score,
            )
            if self.log_dir:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                with open(self.log_dir / "train_final_history_score.jsonl", "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "timestamp": datetime.now().isoformat(),
                                "exp_name": self.exp_name,
                                "epoch": i + 1,
                                "scores": train_eval_score,
                                "loss": train_epoch_loss,
                            }
                        )
                        + "\n"
                    )
                with open(self.log_dir / "eval_final_history_score.jsonl", "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "timestamp": datetime.now().isoformat(),
                                "exp_name": self.exp_name,
                                "epoch": i + 1,
                                "scores": val_eval_score,
                            }
                        )
                        + "\n"
                    )
            mean_val_score = float(np.mean(list(val_eval_score.values())[:-1]))
            if self.ckpt_dir:
                self.ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    self.attention_model.state_dict(),
                    self.ckpt_dir / f"Epoch_{i + 1}.pt",
                )
                if mean_val_score > best_val_score:
                    torch.save(
                        self.attention_model.state_dict(),
                        self.ckpt_dir / f"Best_model_{self.exp_name}.pt",
                    )
            if self.weight_ckpt_dir:
                self.weight_ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    self.weight_model.state_dict(),
                    self.weight_ckpt_dir / f"Epoch_{i + 1}.pt",
                )
                if mean_val_score > best_val_score:
                    torch.save(
                        self.weight_model.state_dict(),
                        self.weight_ckpt_dir / f"Best_model_{self.exp_name}.pt",
                    )
            if mean_val_score > best_val_score:
                best_val_score = mean_val_score
            self.train_dataset.reset()


class AttentionTrainer:
    def __init__(
        self,
        attention_model: torch.nn.Module,
        train_history_rev_index: np.ndarray,
        train_history_len_list: np.ndarray,
        train_news_rev_index: np.ndarray,
        train_impression_len_list: np.ndarray,
        train_news_embeddings: torch.Tensor,
        train_labels: np.ndarray,
        val_history_rev_index: np.ndarray,
        val_history_len_list: np.ndarray,
        val_news_rev_index: np.ndarray,
        val_impression_len_list: np.ndarray,
        val_news_embeddings: torch.Tensor,
        val_labels: np.ndarray,
        log_dir: Optional[Path] = None,
        ckpt_dir: Optional[Path] = None,
        exp_name: str = "",
        max_neg_ratio: Optional[float] = None,
        max_pos_ratio: Optional[float] = None,
        rng: np.random.Generator = np.random.default_rng(1234),
        train_query_news_embeddings: Optional[torch.Tensor] = None,
        val_query_news_embeddings: Optional[torch.Tensor] = None,
        lr: float = 1e-5,
    ):
        self.rng = rng
        self.log_dir = log_dir
        self.exp_name = exp_name
        self.ckpt_dir = ckpt_dir
        self.attention_model = attention_model
        if lr < 0:
            lr = 1e-5
        self.optimizer = AdamW(
            self.attention_model.parameters(),
            lr=lr,
        )

        # self.optimizer = AdamW(
        #     self.attention_model.parameters(),
        #     lr=1e-5,
        # )

        # self.loss_fn = torch.nn.MarginRankingLoss(2)
        self.loss_fn = torch.nn.CrossEntropyLoss()  # For InfoNCE loss
        # self.loss_fn = torch.nn.BCEWithLogitsLoss()  # For classification
        self.train_batch_size = 512  # get_attention_train_batch_size(
        # self.attention_model, self.optimizer
        # )
        print(f"Batch size for training Attention model is {self.train_batch_size}")

        # self.train_dataset = FinalAttentionTrainDataset(
        #     history_rev_index=train_history_rev_index,
        #     history_len_list=train_history_len_list,
        #     news_rev_index=train_news_rev_index,
        #     impression_len_list=train_impression_len_list,
        #     labels=train_labels,
        #     batch_size=self.train_batch_size,
        #     max_neg_raio=max_neg_ratio,
        #     max_pos_ratio=max_pos_ratio,
        #     rng=self.rng,
        # )

        # For InfoNCE loss
        self.train_dataset = FinalAttentionTrainInfoNCEDataset(
            history_rev_index=train_history_rev_index,
            history_len_list=train_history_len_list,
            news_rev_index=train_news_rev_index,
            impression_len_list=train_impression_len_list,
            labels=train_labels,
            batch_size=self.train_batch_size,
            num_neg_per_pos=4,
            rng=self.rng,
        )

        # For classification loss
        # self.train_dataset = FinalAttentionTrainClassificationDataset(
        #     history_rev_index=train_history_rev_index,
        #     history_len_list=train_history_len_list,
        #     news_rev_index=train_news_rev_index,
        #     impression_len_list=train_impression_len_list,
        #     labels=train_labels,
        #     batch_size=self.train_batch_size,
        #     rng=self.rng,
        # )

        self.train_news_embeddings = train_news_embeddings
        if isinstance(train_query_news_embeddings, torch.Tensor):
            self.train_query_news_embeddings = train_query_news_embeddings
        else:
            self.train_query_news_embeddings = train_news_embeddings

        self.train_eval_score_func = partial(
            get_cos_sim_scores,
            history_rev_index=train_history_rev_index,
            history_len_list=train_history_len_list,
            news_rev_index=train_news_rev_index,
            impression_len_list=train_impression_len_list,
            news_embeddings=train_news_embeddings,
            model=self.attention_model,
            query_news_embeddings=self.train_query_news_embeddings,
        )
        self.train_labels = train_labels
        self.train_impression_len_list = train_impression_len_list

        if isinstance(val_query_news_embeddings, torch.Tensor):
            self.val_query_news_embeddings = val_query_news_embeddings
        else:
            self.val_query_news_embeddings = val_news_embeddings

        self.val_eval_score_func = partial(
            get_cos_sim_scores,
            history_rev_index=val_history_rev_index,
            history_len_list=val_history_len_list,
            news_rev_index=val_news_rev_index,
            impression_len_list=val_impression_len_list,
            news_embeddings=val_news_embeddings,
            model=self.attention_model,
            query_news_embeddings=self.val_query_news_embeddings,
        )
        self.val_labels = val_labels
        self.val_impression_len_list = val_impression_len_list

        self.train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            pin_memory=True,
            num_workers=NUM_WORKERS,
            shuffle=False,
            # collate_fn=final_attention_train_collate_fn,
            collate_fn=final_attention_train_infonce_collate_fn,
        )

    def _get_val_score(self, res, impression_len_list, labels):
        grouped_preds = rank_group_preds(
            res.detach().cpu().numpy(), impression_len_list
        )
        return score(grouped_preds, labels)

    def train_one_epoch(self):
        self.attention_model.train()

        losses, counts = [], []
        for (
            history_indices,
            history_attention_mask,
            history_rev_index,
            news_ind_pos_neg,
        ) in tqdm(self.train_dataloader):
            self.optimizer.zero_grad()
            model_input = self.train_query_news_embeddings[
                history_indices
            ] * history_attention_mask.unsqueeze(-1)
            outputs = self.attention_model(
                model_input.to(DEVICE), history_attention_mask.to(DEVICE)
            )
            # res = self.class_model(
            #     torch.concat(
            #         [
            #             outputs[history_rev_index.repeat(2).to(DEVICE)].to(
            #                 dtype=torch.float32
            #             ),
            #             # self.attention_model.add_embedding(
            #             self.train_news_embeddings[news_ind_pos_neg].to(
            #                 DEVICE, dtype=torch.float32
            #             ),
            #             # ),
            #         ],
            #         dim=-1,
            #     )
            # ).squeeze()

            # res = F.cosine_similarity(
            #     outputs[history_rev_index.repeat(2).to(DEVICE)],
            #     self.train_news_embeddings[news_ind_pos_neg].to(DEVICE),
            # )
            # res = F.cosine_similarity(
            #     outputs[history_rev_index.repeat(2).to(DEVICE)],
            #     self.attention_model.add_embedding(
            #         self.train_news_embeddings[news_ind_pos_neg].to(DEVICE)
            #     ),
            # )

            # InfoNCE loss
            res = F.cosine_similarity(
                outputs[history_rev_index.unsqueeze(-1).to(DEVICE)],
                self.train_news_embeddings[news_ind_pos_neg].to(DEVICE),
                dim=-1,
            )
            res[news_ind_pos_neg < 0] = torch.tensor(float("-inf"))

            # loss = self.loss_fn(
            #     *torch.chunk(res, 2),
            #     torch.tensor([1], device=DEVICE, dtype=torch.float32),
            # )

            # For InfoNCE loss
            loss = self.loss_fn(
                res, torch.zeros(len(res), device=DEVICE, dtype=torch.int64)
            )

            # Binary Classification Loss
            # res = F.cosine_similarity(
            #     outputs[history_rev_index.to(DEVICE)],
            #     self.train_news_embeddings[news_ind_pos_neg[:, 0]].to(DEVICE),
            #     dim=-1,
            # )
            # loss = self.loss_fn(
            #     res, news_ind_pos_neg[:, 1].to(device=DEVICE, dtype=res.dtype)
            # )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.attention_model.parameters(),
                max_norm=0.5,
            )
            self.optimizer.step()
            losses.append(loss.item())
            counts.append(len(history_rev_index))
        self.optimizer.zero_grad()
        train_epoch_loss = np.dot(losses, counts) / sum(counts)
        return train_epoch_loss

    def train(
        self,
        num_epochs,
    ):
        best_val_score = -np.inf
        if self.log_dir:
            with open(self.log_dir / "val_times.json", "w") as f:
                f.write("")
        times = []
        for i in range(num_epochs):
            start_time = time()
            train_epoch_loss = self.train_one_epoch()
            end_time = time()
            times.append(end_time - start_time)
            if not self.ckpt_dir:
                # self.train_eval_score_func()
                # self.val_eval_score_func()
                train_eval_score = {"a": 2, "b": 3, "c": 4}
                val_eval_score = {"b": 2, "a": 3, "c": 3}
            else:
                train_eval_score = self._get_val_score(
                    self.train_eval_score_func(),
                    self.train_impression_len_list,
                    self.train_labels,
                )
                val_eval_score = self._get_val_score(
                    self.val_eval_score_func(),
                    self.val_impression_len_list,
                    self.val_labels,
                )

            print(
                i + 1,
                train_epoch_loss,
                "\nTrain Score:",
                train_eval_score,
                "\nVal Score:",
                val_eval_score,
            )
            if self.log_dir:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                with open(self.log_dir / "train_final_history_score.jsonl", "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "timestamp": datetime.now().isoformat(),
                                "exp_name": self.exp_name,
                                "epoch": i + 1,
                                "scores": train_eval_score,
                                "loss": train_epoch_loss,
                            }
                        )
                        + "\n"
                    )
                with open(self.log_dir / "eval_final_history_score.jsonl", "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "timestamp": datetime.now().isoformat(),
                                "exp_name": self.exp_name,
                                "epoch": i + 1,
                                "scores": val_eval_score,
                            }
                        )
                        + "\n"
                    )
            mean_val_score = float(np.mean(list(val_eval_score.values())[:-1]))
            if self.log_dir:
                if self.ckpt_dir:
                    with open(self.log_dir / "val_times.json") as f:
                        train_eval_times = []
                        val_eval_times = []
                        for i, line in enumerate(f.readlines()):
                            if (i % 2) == 0:
                                train_eval_times.append(json.loads(line)["val_time"])
                            else:
                                val_eval_times.append(json.loads(line)["val_time"])

                with open(self.log_dir / "val_times.json", "w") as f:
                    f.write("")
                with open(self.log_dir / "train_times.json", "w") as f:
                    f.write(
                        json.dumps(
                            {
                                "exp_name": self.exp_name,
                                "avg_train_time": np.mean(times).item(),
                                # "avg_train_eval_time": np.mean(train_eval_times).item(),
                                # "avg_val_eval_time": np.mean(val_eval_times).item(),
                            }
                        )
                    )
            if self.ckpt_dir:
                self.ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    self.attention_model.state_dict(),
                    self.ckpt_dir / f"Epoch_{i + 1}.pt",
                )
                # print("saving in azure")
                # buffer = io.BytesIO()
                # torch.save(self.attention_model.state_dict(), buffer)
                # buffer.seek(0)
                # self.container.upload_blob(
                #     str(self.ckpt_dir / f"Epoch_{i+1}.pt"), buffer
                # )
                # buffer.close()
                # print("saving to azure complete")
                if mean_val_score > best_val_score:
                    torch.save(
                        self.attention_model.state_dict(),
                        self.ckpt_dir / "Best_model.pt",
                    )
                    best_val_score = mean_val_score

            self.train_dataset.reset()


class AttentionReduceTrainer:
    def __init__(
        self,
        attention_model: torch.nn.Module,
        reduce_model: torch.nn.Module,
        train_history_rev_index: np.ndarray,
        train_history_len_list: np.ndarray,
        train_news_rev_index: np.ndarray,
        train_impression_len_list: np.ndarray,
        train_news_embeddings: torch.Tensor,
        train_labels: np.ndarray,
        val_history_rev_index: np.ndarray,
        val_history_len_list: np.ndarray,
        val_news_rev_index: np.ndarray,
        val_impression_len_list: np.ndarray,
        val_news_embeddings: torch.Tensor,
        val_labels: np.ndarray,
        log_dir: Optional[Path] = None,
        ckpt_dir: Optional[Path] = None,
        reduce_ckpt_dir: Optional[Path] = None,
        exp_name: str = "",
        max_neg_ratio: Optional[float] = None,
        max_pos_ratio: Optional[float] = None,
        rng: np.random.Generator = np.random.default_rng(1234),
        train_query_news_embeddings: Optional[torch.Tensor] = None,
        val_query_news_embeddings: Optional[torch.Tensor] = None,
    ):
        self.rng = rng
        self.log_dir = log_dir
        self.exp_name = exp_name
        self.ckpt_dir = ckpt_dir
        self.reduce_ckpt_dir = reduce_ckpt_dir
        self.attention_model = attention_model
        self.reduce_model = reduce_model

        self.optimizer = AdamW(
            list(self.attention_model.parameters())
            + list(self.reduce_model.parameters()),
            lr=1e-5,
        )

        self.loss_fn = torch.nn.MarginRankingLoss(2)
        self.train_batch_size = (
            get_attention_train_batch_size(self.attention_model, self.optimizer) // 2
        )
        print(f"Batch size for training Attention model is {self.train_batch_size}")

        self.train_dataset = FinalAttentionTrainDataset(
            history_rev_index=train_history_rev_index,
            history_len_list=train_history_len_list,
            news_rev_index=train_news_rev_index,
            impression_len_list=train_impression_len_list,
            labels=train_labels,
            batch_size=self.train_batch_size,
            max_neg_raio=max_neg_ratio,
            max_pos_ratio=max_pos_ratio,
            rng=self.rng,
        )
        self.train_news_embeddings = train_news_embeddings
        if isinstance(train_query_news_embeddings, torch.Tensor):
            self.train_query_news_embeddings = train_query_news_embeddings
        else:
            self.train_query_news_embeddings = train_news_embeddings

        self.train_eval_score_func = partial(
            get_cos_sim_reduce_scores,
            history_rev_index=train_history_rev_index,
            history_len_list=train_history_len_list,
            news_rev_index=train_news_rev_index,
            impression_len_list=train_impression_len_list,
            news_embeddings=train_news_embeddings,
            attention_model=self.attention_model,
            reduce_model=self.reduce_model,
            query_news_embeddings=self.train_query_news_embeddings,
        )
        self.train_labels = train_labels
        self.train_impression_len_list = train_impression_len_list

        if isinstance(val_query_news_embeddings, torch.Tensor):
            val_query_news_embeddings = val_query_news_embeddings
        else:
            val_query_news_embeddings = val_news_embeddings

        self.val_eval_score_func = partial(
            get_cos_sim_reduce_scores,
            history_rev_index=val_history_rev_index,
            history_len_list=val_history_len_list,
            news_rev_index=val_news_rev_index,
            impression_len_list=val_impression_len_list,
            news_embeddings=val_news_embeddings,
            attention_model=self.attention_model,
            reduce_model=self.reduce_model,
            query_news_embeddings=val_query_news_embeddings,
        )
        self.val_labels = val_labels
        self.val_impression_len_list = val_impression_len_list

        self.train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            pin_memory=True,
            num_workers=NUM_WORKERS,
            shuffle=False,
            collate_fn=final_attention_train_collate_fn,
        )

    def _get_val_score(self, res, impression_len_list, labels):
        grouped_preds = rank_group_preds(
            res.detach().cpu().numpy(), impression_len_list
        )
        return score(grouped_preds, labels)

    def train_one_epoch(self):
        self.attention_model.train()

        losses, counts = [], []
        for (
            history_indices,
            history_attention_mask,
            history_rev_index,
            news_ind_pos_neg,
        ) in tqdm(self.train_dataloader):
            self.optimizer.zero_grad()
            model_input = self.reduce_model(
                (
                    self.train_query_news_embeddings[history_indices]
                    * history_attention_mask.unsqueeze(-1)
                ).to(DEVICE)
            )
            outputs = self.attention_model(
                model_input.to(DEVICE), history_attention_mask.to(DEVICE)
            )

            res = F.cosine_similarity(
                outputs[history_rev_index.repeat(2).to(DEVICE)],
                self.reduce_model(
                    self.train_news_embeddings[news_ind_pos_neg].to(DEVICE)
                ),
            )

            loss = self.loss_fn(
                *torch.chunk(res, 2),
                torch.tensor([1], device=DEVICE, dtype=torch.float32),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.attention_model.parameters(),
                max_norm=0.5,
            )
            self.optimizer.step()
            losses.append(loss.item())
            counts.append(len(history_rev_index))
        self.optimizer.zero_grad()
        train_epoch_loss = np.dot(losses, counts) / sum(counts)
        return train_epoch_loss

    def train(
        self,
        num_epochs,
    ):
        best_val_score = -np.inf
        for i in range(num_epochs):
            train_epoch_loss = self.train_one_epoch()
            train_eval_score = self._get_val_score(
                self.train_eval_score_func(),
                self.train_impression_len_list,
                self.train_labels,
            )
            val_eval_score = self._get_val_score(
                self.val_eval_score_func(),
                self.val_impression_len_list,
                self.val_labels,
            )

            print(
                i + 1,
                train_epoch_loss,
                "\nTrain Score:",
                train_eval_score,
                "\nVal Score:",
                val_eval_score,
            )
            if self.log_dir:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                with open(self.log_dir / "train_final_history_score.jsonl", "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "timestamp": datetime.now().isoformat(),
                                "exp_name": self.exp_name,
                                "epoch": i + 1,
                                "scores": train_eval_score,
                                "loss": train_epoch_loss,
                            }
                        )
                        + "\n"
                    )
                with open(self.log_dir / "eval_final_history_score.jsonl", "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "timestamp": datetime.now().isoformat(),
                                "exp_name": self.exp_name,
                                "epoch": i + 1,
                                "scores": val_eval_score,
                            }
                        )
                        + "\n"
                    )
            mean_val_score = float(np.mean(list(val_eval_score.values())[:-1]))
            if self.ckpt_dir:
                self.ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    self.attention_model.state_dict(),
                    self.ckpt_dir / f"Epoch_{i + 1}.pt",
                )
                if mean_val_score > best_val_score:
                    torch.save(
                        self.attention_model.state_dict(),
                        self.ckpt_dir / f"Best_model_{self.exp_name}.pt",
                    )
            if self.reduce_ckpt_dir:
                self.reduce_ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    self.reduce_model.state_dict(),
                    self.reduce_ckpt_dir / f"Epoch_{i + 1}.pt",
                )
                if mean_val_score > best_val_score:
                    torch.save(
                        self.reduce_model.state_dict(),
                        self.reduce_ckpt_dir / f"Best_model_{self.exp_name}.pt",
                    )
            if mean_val_score > best_val_score:
                best_val_score = mean_val_score
            self.train_dataset.reset()


class AttentionAttentionTrainer:
    def __init__(
        self,
        db_name: str,
        token_attention_model: torch.nn.Module,
        final_attention_model: torch.nn.Module,
        train_history_rev_index: np.ndarray,
        train_history_len_list: np.ndarray,
        train_news_rev_index: np.ndarray,
        train_impression_len_list: np.ndarray,
        train_labels: np.ndarray,
        log_dir: Optional[Path] = None,
        token_ckpt_dir: Optional[Path] = None,
        final_attn_ckpt_dir: Optional[Path] = None,
        exp_name: str = "",
        max_neg_ratio: Optional[float] = None,
        max_pos_ratio: Optional[float] = None,
        rng: np.random.Generator = np.random.default_rng(1234),
    ):
        self.rng = rng
        self.log_dir = log_dir
        self.exp_name = exp_name
        self.token_ckpt_dir = token_ckpt_dir
        self.final_attn_ckpt_dir = final_attn_ckpt_dir
        self.token_attention_model = token_attention_model
        self.final_attention_model = final_attention_model

        self.optimizer = AdamW(
            list(self.token_attention_model.parameters())
            + list(self.final_attention_model.parameters()),
            lr=1e-6,
        )

        self.loss_fn = torch.nn.MarginRankingLoss(2)
        self.train_batch_size = get_attention_attention_train_batch_size(
            token_model=self.token_attention_model,
            final_attention=self.final_attention_model,
            optimizer=self.optimizer,
        )
        print(f"Batch size for training Attention model is {self.train_batch_size}")

        self.train_dataset = FinalAttentionTrainDataset(
            history_rev_index=train_history_rev_index,
            history_len_list=train_history_len_list,
            news_rev_index=train_news_rev_index,
            impression_len_list=train_impression_len_list,
            labels=train_labels,
            batch_size=self.train_batch_size,
            max_neg_raio=max_neg_ratio,
            max_pos_ratio=max_pos_ratio,
            # history_maxlen=IMPRESSION_MAXLEN,
            rng=self.rng,
        )

        self.connection = sqlite3.connect(db_name)
        account_url = os.environ["ACCOUNT_URL"]
        container_name = os.environ["CONTAINER_NAME"]
        blob_sas_token = os.environ["BLOB_SAS_TOKEN"]

        self.container = ContainerClient(
            account_url=account_url,
            container_name=container_name,
            credential=blob_sas_token,
        )

        train_collate_fn = partial(
            attention_attention_train_collate_fn, conn=self.connection
        )

        self.train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            pin_memory=True,
            num_workers=NUM_WORKERS,
            shuffle=False,
            collate_fn=train_collate_fn,
        )

    def train_one_epoch(self):
        self.token_attention_model.train()
        self.final_attention_model.train()

        # losses, counts = [], []
        running_loss, running_count = 0, 0
        batch_num = 0
        for (
            token_embeds,
            token_attn_mask,
            hist_indices,
            hist_attn_mask,
            news_ind_pos_neg,
        ) in tqdm(self.train_dataloader):
            batch_num += 1
            self.optimizer.zero_grad()
            first_res = self.token_attention_model(
                token_embeds.to(DEVICE, dtype=torch.float32), token_attn_mask.to(DEVICE)
            )
            second_res = first_res[hist_indices] * hist_attn_mask.unsqueeze(-1).to(
                DEVICE
            )
            outputs = self.final_attention_model(second_res, hist_attn_mask.to(DEVICE))

            res = F.cosine_similarity(
                outputs.repeat((2, 1)).to(DEVICE),
                first_res[news_ind_pos_neg].to(DEVICE),
            )

            loss = self.loss_fn(
                *torch.chunk(res, 2),
                torch.tensor([1], device=DEVICE, dtype=torch.float32),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.token_attention_model.parameters())
                + list(self.final_attention_model.parameters()),
                max_norm=0.5,
            )
            self.optimizer.step()
            if pd.isna(loss.item()):
                print("Nan loss found. Please check")
                break
            running_loss += loss.item() * len(hist_indices)
            running_count += len(hist_indices)
            # losses.append(loss.item())
            # counts.append(len(hist_indices))
            # if (batch_num % 1000) == 0:
            #     print(running_loss / running_count)
            #     if self.token_ckpt_dir:
            #         self.token_ckpt_dir.mkdir(parents=True, exist_ok=True)
            #         # torch.save(
            #         #     self.token_attention_model.state_dict(),
            #         #     self.token_ckpt_dir / f"Epoch_{1}_batch_{batch_num}.pt",
            #         # )
            #         buffer = io.BytesIO()
            #         torch.save(
            #             self.token_attention_model.state_dict(),
            #             buffer,
            #         )
            #         buffer.seek(0)
            #         self.container.upload_blob(
            #             str(self.token_ckpt_dir / f"Epoch_{1}_batch_{batch_num}.pt"),
            #             buffer,
            #         )
            #         buffer.close()
            #     if self.final_attn_ckpt_dir:
            #         self.final_attn_ckpt_dir.mkdir(parents=True, exist_ok=True)
            #         # torch.save(
            #         #     self.final_attention_model.state_dict(),
            #         #     self.final_attn_ckpt_dir / f"Epoch_{1}_batch_{batch_num}.pt",
            #         # )
            #         buffer = io.BytesIO()
            #         torch.save(
            #             self.final_attention_model.state_dict(),
            #             buffer,
            #         )
            #         buffer.seek(0)
            #         self.container.upload_blob(
            #             str(
            #                 self.final_attn_ckpt_dir / f"Epoch_{1}_batch_{batch_num}.pt"
            #             ),
            #             buffer,
            #         )
            #         buffer.close()
        self.optimizer.zero_grad()
        train_epoch_loss = running_loss / running_count
        return train_epoch_loss

    def train(
        self,
        num_epochs,
    ):
        for i in range(num_epochs):
            train_epoch_loss = self.train_one_epoch()
            # train_eval_score = self._get_val_score(
            #     self.train_eval_score_func(),
            #     self.train_impression_len_list,
            #     self.train_labels,
            # )
            # val_eval_score = self._get_val_score(
            #     self.val_eval_score_func(),
            #     self.val_impression_len_list,
            #     self.val_labels,
            # )

            print(
                i + 1,
                train_epoch_loss,
                # "\nTrain Score:",
                # train_eval_score,
                # "\nVal Score:",
                # val_eval_score,
            )
            if self.log_dir:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                with open(self.log_dir / "train_final_history_score.jsonl", "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "timestamp": datetime.now().isoformat(),
                                "exp_name": self.exp_name,
                                "epoch": i + 1,
                                # "scores": train_eval_score,
                                "loss": train_epoch_loss,
                            }
                        )
                        + "\n"
                    )
                # with open(self.log_dir / "eval_final_history_score.jsonl", "a") as f:
                #     f.write(
                #         json.dumps(
                #             {
                #                 "timestamp": datetime.now().isoformat(),
                #                 "exp_name": self.exp_name,
                #                 "epoch": i + 1,
                #                 "scores": val_eval_score,
                #             }
                #         )
                #         + "\n"
                #     )
            # mean_val_score = float(np.mean(list(val_eval_score.values())[:-1]))
            if self.token_ckpt_dir:
                self.token_ckpt_dir.mkdir(parents=True, exist_ok=True)
                # torch.save(
                #     self.token_attention_model.state_dict(),
                #     self.token_ckpt_dir / f"Epoch_{i+1}.pt",
                # )
                buffer = io.BytesIO()
                torch.save(self.token_attention_model.state_dict(), buffer)
                buffer.seek(0)
                self.container.upload_blob(
                    str(self.token_ckpt_dir / f"Epoch_{i + 1}.pt"), buffer
                )
                buffer.close()
            if self.final_attn_ckpt_dir:
                self.final_attn_ckpt_dir.mkdir(parents=True, exist_ok=True)
                # torch.save(
                #     self.final_attention_model.state_dict(),
                #     self.final_attn_ckpt_dir / f"Epoch_{i+1}.pt",
                # )
                buffer = io.BytesIO()
                torch.save(self.final_attention_model.state_dict(), buffer)
                buffer.seek(0)
                self.container.upload_blob(
                    str(self.final_attn_ckpt_dir / f"Epoch_{i + 1}.pt"), buffer
                )
                buffer.close()
                # if mean_val_score > best_val_score:
                #     torch.save(
                #         self.attention_model.state_dict(),
                #         self.ckpt_dir / f"Best_model_{self.exp_name}.pt",
                #     )
                #     best_val_score = mean_val_score

            self.train_dataset.reset()
        self.connection.close()
