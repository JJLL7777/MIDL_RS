"""
Region-level dual-branch model (Section 2.2 of the paper).

Per 1 x 1 mm region:
    image branch : 16 UNI2-h tile embeddings (3072-d) -> LayerNorm, Linear -> d_img, ReLU, dropout,
                   gated-attention pool over the 16 tiles, LayerNorm                    -> z^u_r
    graph branch : one cell graph over the whole region -> GCN (L layers, width d_g, BatchNorm,
                   ReLU, dropout) -> mean || max readout -> Linear, ReLU, LayerNorm     -> z^g_r
    fusion       : z_r = [ g * z^u_r || z^g_r ], g a learned scalar initialised at 1
Per slide: gated attention MIL over its regions -> LayerNorm, Linear(64), ReLU, dropout -> logit.

mode = gated | img | graph  (img / graph keep one branch only: the ablations).
"""
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATConv, GCNConv, GINConv, global_mean_pool, global_max_pool
from torch_geometric.utils import softmax as pyg_softmax


class PatchGNN(nn.Module):
    """
    GNN backbone applied independently to every patch cell-graph.
    Readout: global mean‖max concat → projection → patch embedding [hidden].

    gnn_type = "gat"  : Graph Attention Network (4 heads)
    gnn_type = "sage" : GraphSAGE
    gnn_type = "gcn"  : Graph Convolutional Network
    gnn_type = "gin"  : Graph Isomorphism Network (2-layer MLP per conv)
    """

    def __init__(self, in_dim: int, hidden: int, n_layers: int = 3,
                 gnn_type: str = "gat", dropout: float = 0.25):
        super().__init__()
        if gnn_type not in ("gat", "sage", "gcn", "gin"):
            raise ValueError(f"gnn_type must be gat|sage|gcn|gin, got '{gnn_type}'")
        self.dropout  = dropout
        self.gnn_type = gnn_type
        self.convs    = nn.ModuleList()
        self.norms    = nn.ModuleList()

        d = in_dim
        for _ in range(n_layers):
            if gnn_type == "gat":
                heads = 4
                self.convs.append(
                    GATConv(d, hidden // heads, heads=heads,
                            dropout=dropout, concat=True)
                )
            elif gnn_type == "sage":
                self.convs.append(SAGEConv(d, hidden))
            elif gnn_type == "gcn":
                self.convs.append(GCNConv(d, hidden))
            else:  # gin
                mlp = nn.Sequential(
                    nn.Linear(d, hidden), nn.ReLU(),
                    nn.Linear(hidden, hidden),
                )
                self.convs.append(GINConv(mlp, train_eps=True))
            self.norms.append(nn.BatchNorm1d(hidden))
            d = hidden

        self.proj = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.ReLU(),
        )

    def forward(self, x, edge_index, node_to_patch):
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x, edge_index)
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        h = torch.cat([
            global_mean_pool(x, node_to_patch),
            global_max_pool(x, node_to_patch),
        ], dim=1)                           # [num_patches, 2*hidden]
        return self.proj(h)                 # [num_patches, hidden]


# ─────────────────────────────────────────────────────────────────────────────
# Method 1: Mean‖Max Pooling  (simple baseline)


class AttentionMILAggregator(nn.Module):
    """
    Gated attention MIL:
        a_i = softmax_j( V · (tanh(W·h_i) ⊙ sigmoid(U·h_i)) )
        slide = Σ_i  a_i · h_i

    Attention weights are interpretable — high-weight patches drive the
    slide-level prediction. Use get_attention_weights() to inspect them.
    """

    def __init__(self, hidden: int, attn_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.out_dim  = hidden
        self.dropout  = dropout
        self.W = nn.Linear(hidden, attn_dim, bias=False)
        self.U = nn.Linear(hidden, attn_dim, bias=False)
        self.V = nn.Linear(attn_dim,      1, bias=False)

    def _logits(self, patch_emb):
        return self.V(
            torch.tanh(self.W(patch_emb)) * torch.sigmoid(self.U(patch_emb))
        ).squeeze(-1)                       # [num_patches]

    def forward(self, patch_emb, patch_to_slide, num_slides, **_):
        logits = self._logits(patch_emb)
        logits = F.dropout(logits, p=self.dropout, training=self.training)
        # per-slide softmax using torch_geometric scatter softmax
        a = pyg_softmax(logits, patch_to_slide, num_nodes=num_slides)  # [num_patches]

        slide = torch.zeros(num_slides, patch_emb.size(1), device=patch_emb.device)
        slide.scatter_add_(
            0,
            patch_to_slide.unsqueeze(1).expand_as(patch_emb),
            a.unsqueeze(1) * patch_emb,
        )
        return slide                        # [num_slides, hidden]


class TileAttnPool(nn.Module):
    """Gated attention (Ilse et al.) over the tiles of each region."""
    def __init__(self, d, attn=64):
        super().__init__()
        self.a = nn.Sequential(nn.Linear(d, attn), nn.Tanh())
        self.b = nn.Sequential(nn.Linear(d, attn), nn.Sigmoid())
        self.w = nn.Linear(attn, 1)

    def forward(self, h):                       # [R, T, d]
        s = self.w(self.a(h) * self.b(h)).squeeze(-1)
        return (torch.softmax(s, dim=1).unsqueeze(-1) * h).sum(1)


class RegionModel(nn.Module):
    def __init__(self, in_dim=13, d_g=64, d_img=128, img_in=3072, gnn_layers=3,
                 gnn_type="gcn", mode="gated", dropout=0.3):
        super().__init__()
        assert mode in ("gated", "img", "graph")
        self.mode = mode
        d = 0
        if mode != "graph":
            self.img_proj = nn.Sequential(nn.LayerNorm(img_in), nn.Linear(img_in, d_img),
                                          nn.ReLU(), nn.Dropout(dropout))
            self.tile_pool = TileAttnPool(d_img)
            self.img_norm = nn.LayerNorm(d_img)
            d += d_img
        if mode != "img":
            self.gnn = PatchGNN(in_dim, d_g, gnn_layers, gnn_type, dropout)
            self.graph_norm = nn.LayerNorm(d_g)
            d += d_g
        if mode == "gated":
            self.img_gate = nn.Parameter(torch.ones(1))
        self.agg = AttentionMILAggregator(d)
        self.head = nn.Sequential(nn.LayerNorm(self.agg.out_dim), nn.Linear(self.agg.out_dim, 64),
                                  nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def region_embedding(self, graphs, img):
        parts = []
        if self.mode != "graph":
            im = self.img_norm(self.tile_pool(self.img_proj(img.float())))
            parts.append(self.img_gate * im if self.mode == "gated" else im)
        if self.mode != "img":
            parts.append(self.graph_norm(self.gnn(graphs.x, graphs.edge_index, graphs.batch)))
        return torch.cat(parts, dim=1)

    def forward(self, graphs, img, region_to_slide, num_slides):
        z = self.region_embedding(graphs, img)
        return self.head(self.agg(z, region_to_slide, num_slides)).squeeze(-1)
