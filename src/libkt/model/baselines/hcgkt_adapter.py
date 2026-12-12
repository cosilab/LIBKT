"""Dataset-backed HCGKT adapter.

The vendored pykt HCGKT implementation hardcodes public benchmark graph and
text-embedding files. This adapter keeps the HCGKT model structure intact, but
initializes those graph/KC components from LIBKT's exported Q-matrix and
skill-prerequisite graph.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from pykt.models.hcgkt import Architecture
from torch import nn

CONCEPT_FEATURE_DIM = 1024


class DatasetGCNConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, p: float) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.w = nn.Parameter(torch.empty(in_dim, out_dim))
        self.b = nn.Parameter(torch.empty(out_dim))
        self.dropout = nn.Dropout(p=p)
        nn.init.xavier_uniform_(self.w)
        nn.init.zeros_(self.b)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = self.dropout(x)
        x = torch.matmul(x, self.w)
        adj = adj.to(x.device)
        if adj.is_sparse:
            x = torch.sparse.mm(adj.float().coalesce(), x)
        else:
            x = torch.matmul(adj.float(), x)
        return x + self.b


class DatasetMLPPredictor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size, bias=True),
            nn.BatchNorm1d(hidden_size),
            nn.PReLU(),
            nn.Linear(hidden_size, output_size, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _contrastive_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = F.normalize(x, dim=-1, p=2)
    y = F.normalize(y, dim=-1, p=2)
    return 2 - 2 * (x * y).sum(dim=-1)


class DatasetBGRL(nn.Module):
    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.online_encoder = DatasetGCNConv(d_model, d_model, dropout)
        self.decoder = DatasetGCNConv(d_model, d_model, dropout)
        self.predictor = DatasetMLPPredictor(d_model, d_model, d_model)
        self.target_encoder = copy.deepcopy(self.online_encoder)
        self.fc1 = nn.Linear(d_model, d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        for param in self.target_encoder.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def update_target_network(self, mm: float) -> None:
        for online_param, target_param in zip(
            self.online_encoder.parameters(), self.target_encoder.parameters()
        ):
            target_param.data.mul_(mm).add_(online_param.data, alpha=1.0 - mm)

    def forward(
        self, x: torch.Tensor, adj: torch.Tensor, perb: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if perb is None:
            return x + self.online_encoder(x, adj), x.new_tensor(0.0)

        x1, adj1 = x, adj
        x2, adj2 = x + perb.to(x.device), adj
        embed = x2 + self.online_encoder(x2, adj2)

        online_x = self.online_encoder(x1, adj1)
        online_y = self.online_encoder(x2, adj2)
        with torch.no_grad():
            target_y = self.target_encoder(x1, adj1).detach()
            target_x = self.target_encoder(x2, adj2).detach()

        online_x = self.predictor(online_x)
        online_y = self.predictor(online_y)
        loss = (
            _contrastive_loss(online_x, target_x)
            + _contrastive_loss(online_y, target_y)
        ).mean()
        return embed, loss


def _get_kc_embedding(
    concept_map: torch.Tensor,
    concept_features: torch.Tensor,
    padding_idx: int = -1,
) -> torch.Tensor:
    batch_size, seq_len, max_concepts = concept_map.shape
    dim = concept_features.size(1)
    mask = concept_map != padding_idx

    concept_map = concept_map.clamp(min=0)
    flat_concepts = concept_map.reshape(-1)
    flat_embeddings = F.embedding(flat_concepts, concept_features)
    embeddings = flat_embeddings.view(batch_size, seq_len, max_concepts, dim)

    mask = mask.unsqueeze(-1).expand(-1, -1, -1, dim)
    masked_embeddings = embeddings * mask.float()
    concept_counts = mask.sum(dim=2, keepdim=True).clamp(min=1.0)
    pooled_embeddings = masked_embeddings.sum(dim=2) / concept_counts.squeeze(2)
    return pooled_embeddings.squeeze(0)


class DatasetSFMCL(nn.Module):
    def __init__(
        self,
        skill_max: int,
        positive_matrix: torch.Tensor,
        pro_max: int,
        d_model: int,
        dropout: float,
        question_concept_map: torch.Tensor,
        concept_features: torch.Tensor,
    ) -> None:
        super().__init__()
        del positive_matrix
        self.d_model = d_model
        self.pro_max = pro_max
        self.skill_max = skill_max
        self.gcl = DatasetBGRL(d_model, dropout)
        self.gcn = DatasetGCNConv(d_model, d_model, dropout)
        self.ans_embed = nn.Embedding(2, d_model)
        self.change = nn.Linear(CONCEPT_FEATURE_DIM, d_model)
        self.register_buffer("question_concept_map", question_concept_map.long())
        self.register_buffer("concept_features", concept_features.float())
        self._init_weights()
        self.pro_embed = nn.Parameter(self._initial_question_embeddings())

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)

    def _initial_question_embeddings(self) -> torch.Tensor:
        concept_map = self.question_concept_map.unsqueeze(0)
        question_features = _get_kc_embedding(concept_map, self.concept_features)
        return self.change(question_features)

    def forward(
        self,
        last_pro: torch.Tensor,
        last_ans: torch.Tensor,
        next_pro: torch.Tensor,
        matrix: torch.Tensor,
        perb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del last_ans
        pro_embed, contrast_loss = self.gcl(self.pro_embed, matrix, perb)
        contrast_loss = 0.1 * contrast_loss
        last_pro_embed = F.embedding(last_pro, pro_embed)
        next_pro_embed = F.embedding(next_pro, pro_embed)
        return last_pro_embed, next_pro_embed, contrast_loss


class SafeHCGKT(nn.Module):
    def __init__(
        self,
        n_question: int,
        n_pid: int,
        d_model: int,
        n_blocks: int,
        dropout: float,
        d_ff: int = 256,
        loss1: float = 0.5,
        loss2: float = 0.5,
        loss3: float = 0.5,
        start: int = 50,
        num_layers: int = 2,
        nheads: int = 4,
        seq_len: int = 200,
        kq_same: int = 1,
        final_fc_dim: int = 512,
        final_fc_dim2: int = 256,
        num_attn_heads: int = 8,
        separate_qa: bool = False,
        l2: float = 1e-5,
        emb_type: str = "qid",
        emb_path: str = "",
        pretrain_dim: int = 768,
        K: int = 3,
        dropout_sfm: float = 0.4,
        step_size: float | None = None,
        step_m: int | None = None,
        grad_clip: float | None = None,
        mm: float | None = None,
        hcgkt_assets: dict[str, np.ndarray] | None = None,
        hcgkt_assets_path: str | None = None,
        **_: Any,
    ) -> None:
        super().__init__()
        del loss1, loss2, loss3, start, num_layers, nheads, emb_path, pretrain_dim
        self.model_name = "hcgkt"
        self.adapter_name = "safe_hcgkt_dataset_graph"
        self.n_question = n_question
        self.dropout = dropout
        self.dropout_sfm = dropout_sfm
        self.kq_same = kq_same
        self.n_pid = n_pid
        self.l2 = l2
        self.model_type = self.model_name
        self.separate_qa = separate_qa
        self.emb_type = emb_type
        self.K = K
        self.step_size = step_size
        self.step_m = step_m
        self.grad_clip = grad_clip
        self.mm = mm
        embed_l = d_model

        assets = hcgkt_assets or _load_hcgkt_assets(
            hcgkt_assets_path,
            n_question,
            n_pid,
        )
        self.register_buffer("matrix", _sparse_tensor(assets["positive_matrix"]))

        if self.n_pid > 0:
            if emb_type.find("scalar") != -1:
                self.difficult_param = nn.Embedding(self.n_pid + 1, 1)
            else:
                self.difficult_param = nn.Embedding(self.n_pid + 1, embed_l)
            self.q_embed_diff = nn.Embedding(self.n_question + 1, embed_l)
            self.qa_embed_diff = nn.Embedding(2 * self.n_question + 1, embed_l)

        if emb_type.startswith("qid"):
            self.q_embed = nn.Embedding(self.n_question, embed_l)
            self.qa_embed = (
                nn.Embedding(2 * self.n_question + 1, embed_l)
                if self.separate_qa
                else nn.Embedding(2, embed_l)
            )

        self.w_K = nn.Parameter(torch.zeros(num_attn_heads))
        self.w_0 = nn.Parameter(torch.tensor(0.1))
        self.model = Architecture(
            n_question=n_question,
            n_blocks=n_blocks,
            n_heads=num_attn_heads,
            dropout=dropout,
            d_model=d_model,
            d_feature=d_model // num_attn_heads,
            d_ff=d_ff,
            kq_same=self.kq_same,
            model_type=self.model_type,
            seq_len=seq_len,
            K=self.K,
            w_k=self.w_K,
            w_0=self.w_0,
        )
        self.out = nn.Sequential(
            nn.Linear(d_model + embed_l, final_fc_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(final_fc_dim, final_fc_dim2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(final_fc_dim2, 1),
        )
        self.sfm_cl = DatasetSFMCL(
            self.n_question,
            self.matrix,
            self.n_pid,
            d_model,
            self.dropout_sfm,
            torch.as_tensor(assets["question_concept_map"], dtype=torch.long),
            torch.as_tensor(assets["concept_features"], dtype=torch.float32),
        )
        self.reset()

    def reset(self) -> None:
        if self.n_pid <= 0:
            return
        for param in self.parameters():
            if param.ndimension() > 0 and param.size(0) == self.n_pid + 1:
                torch.nn.init.constant_(param, 0.0)

    def base_emb(
        self, q_data: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_embed_data = self.q_embed(q_data)
        if self.separate_qa:
            qa_data = q_data + self.n_question * target
            qa_embed_data = self.qa_embed(qa_data)
        else:
            qa_embed_data = self.qa_embed(target) + q_embed_data
        return q_embed_data, qa_embed_data

    def get_attn_pad_mask(self, sm: torch.Tensor) -> torch.Tensor:
        batch_size, length = sm.size()
        pad_attn_mask = sm.data.eq(0).unsqueeze(1)
        pad_attn_mask = pad_attn_mask.expand(batch_size, length, length)
        return pad_attn_mask.repeat(getattr(self, "nhead", 1), 1, 1)

    def forward(
        self,
        dcur: dict[str, torch.Tensor],
        qtest: bool = False,
        train: bool = False,
        perb: torch.Tensor | None = None,
    ):
        q = dcur["qseqs"].long()
        c = dcur["cseqs"].long()
        r = dcur["rseqs"].long()
        qshft = dcur["shft_qseqs"].long()
        cshft = dcur["shft_cseqs"].long()
        rshft = dcur["shft_rseqs"].long()

        q_data = torch.cat((c[:, 0:1], cshft), dim=1)
        target = torch.cat((r[:, 0:1], rshft), dim=1)

        xemb, next_xemb, contrast_loss = self.sfm_cl(
            q,
            r,
            qshft,
            self.matrix,
            perb,
        )
        all_que_emb = torch.cat((xemb[:, 0:1], next_xemb), dim=1)

        if self.emb_type.startswith("qid"):
            q_embed_data, qa_embed_data = self.base_emb(q_data, target)
        else:
            raise ValueError(f"Unsupported HCGKT emb_type: {self.emb_type!r}")

        if self.n_pid > 0 and self.emb_type.find("norasch") == -1:
            q_embed_diff_data = self.q_embed_diff(q_data)
            pid_embed_data = all_que_emb
            if self.emb_type.find("aktrasch") == -1:
                q_embed_data = q_embed_data + pid_embed_data
            else:
                q_embed_data = q_embed_data + pid_embed_data * q_embed_diff_data
                qa_embed_diff_data = self.qa_embed_diff(target)
                qa_embed_data = qa_embed_data + pid_embed_data * (
                    qa_embed_diff_data + q_embed_diff_data
                )

        y2, y3 = 0, 0
        d_output = self.model(q_embed_data, qa_embed_data)
        concat_q = torch.cat([d_output, q_embed_data], dim=-1)
        output = self.out(concat_q).squeeze(-1)
        preds = torch.sigmoid(output)

        if train:
            return preds, y2, y3, contrast_loss
        if qtest:
            return preds, concat_q
        return preds


def _load_hcgkt_assets(
    path: str | None, n_question: int, n_pid: int
) -> dict[str, np.ndarray]:
    if path:
        assets_path = Path(path)
        if assets_path.exists():
            with np.load(assets_path, allow_pickle=False) as raw:
                return {
                    "positive_matrix": raw["positive_matrix"],
                    "question_concept_map": raw["question_concept_map"],
                    "concept_features": raw["concept_features"],
                }
    return _default_hcgkt_assets(n_question, n_pid)


def _default_hcgkt_assets(n_question: int, n_pid: int) -> dict[str, np.ndarray]:
    positive_matrix = np.eye(max(1, n_pid), dtype=np.float32)
    question_concept_map = np.arange(max(1, n_pid), dtype=np.int64).reshape(
        -1, 1
    ) % max(1, n_question)
    concept_features = np.zeros(
        (max(1, n_question), CONCEPT_FEATURE_DIM), dtype=np.float32
    )
    for idx in range(max(1, n_question)):
        concept_features[idx, idx % CONCEPT_FEATURE_DIM] = 1.0
    return {
        "positive_matrix": positive_matrix,
        "question_concept_map": question_concept_map,
        "concept_features": concept_features,
    }


def _sparse_tensor(matrix: np.ndarray) -> torch.Tensor:
    dense = np.asarray(matrix, dtype=np.float32)
    if dense.ndim != 2 or dense.shape[0] != dense.shape[1]:
        raise ValueError("HCGKT positive_matrix must be a square matrix.")
    if not np.any(dense):
        np.fill_diagonal(dense, 1.0)
    rows, cols = np.nonzero(dense)
    indices = torch.tensor(np.vstack([rows, cols]), dtype=torch.long)
    values = torch.tensor(dense[rows, cols], dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, size=dense.shape).coalesce()
