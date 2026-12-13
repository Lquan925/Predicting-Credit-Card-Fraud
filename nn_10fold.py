import warnings
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from features_clean import build_clean_features, add_nested_te, prepare_nn_data


class ResBlock(nn.Module):
    def __init__(self, dim, dropout=0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.block(x)


class TabularResNet(nn.Module):
    def __init__(self, num_features, cat_dims, hidden_dim=256, dropout=0.25):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_classes, min(24, max(4, (num_classes + 1) // 2)))
            for num_classes in cat_dims
        ])
        emb_dim = sum(e.embedding_dim for e in self.embeddings)
        in_dim = num_features + emb_dim

        self.input_layer = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.res1 = ResBlock(hidden_dim, dropout=dropout)
        self.res2 = ResBlock(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x_num, x_cat):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat([x_num] + embs, dim=1)
        x = self.input_layer(x)
        x = self.res1(x)
        x = self.res2(x)
        return self.head(x).squeeze(-1)


def predict_batches(model, x_num, x_cat, device, batch_size=8192):
    model.eval()
    preds = []
    n = len(x_num)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            bn = torch.from_numpy(x_num[start:end]).to(device)
            bc = torch.from_numpy(x_cat[start:end]).to(device)
            logits = model(bn, bc)
            preds.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(preds)


if __name__ == '__main__':
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"1. Đang chạy Tabular ResNet-MLP 10-Fold trên thiết bị: {device}", flush=True)

    X, y, X_test, test_ids = build_clean_features()
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    oof_nn = np.zeros(len(X))
    test_nn = np.zeros(len(X_test))

    epochs = 12
    batch_size = 4096

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        torch.manual_seed(42 + fold)
        X_tr, y_tr = X.iloc[train_idx].copy(), y[train_idx]
        X_va, y_va = X.iloc[val_idx].copy(), y[val_idx]
        X_te = X_test.copy()

        X_tr, X_va, X_te = add_nested_te(X_tr, y_tr, X_va, X_te)
        X_tr_num, X_tr_cat, X_va_num, X_va_cat, X_te_num, X_te_cat, cat_dims = prepare_nn_data(
            X_tr, X_va, X_te, seed=42 + fold
        )

        train_ds = TensorDataset(
            torch.from_numpy(X_tr_num),
            torch.from_numpy(X_tr_cat),
            torch.from_numpy(y_tr.astype(np.float32))
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        model = TabularResNet(X_tr_num.shape[1], cat_dims, hidden_dim=256, dropout=0.25).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        criterion = nn.BCEWithLogitsLoss()

        best_auc = -np.inf
        best_va_pred = None
        best_state = None

        for epoch in range(epochs):
            model.train()
            for bn, bc, by in train_loader:
                bn, bc, by = bn.to(device), bc.to(device), by.to(device)
                optimizer.zero_grad()
                logits = model(bn, bc)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
            scheduler.step()

            va_pred = predict_batches(model, X_va_num, X_va_cat, device)
            va_auc = roc_auc_score(y_va, va_pred)
            if va_auc > best_auc:
                best_auc = va_auc
                best_va_pred = va_pred
                best_state = {k: v.to(device='cpu', copy=True) for k, v in model.state_dict().items()}

        oof_nn[val_idx] = best_va_pred
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        test_nn += predict_batches(model, X_te_num, X_te_cat, device) / skf.n_splits

        print(f"[NN ResNet 10-Fold] Fold {fold + 1:2d}/10 Best ROC-AUC: {best_auc:.6f}", flush=True)

    cv_auc = roc_auc_score(y, oof_nn)
    print(f"\\n>>> OVERALL 10-FOLD OOF ROC-AUC (TABULAR RESNET NN): {cv_auc:.6f} <<<", flush=True)

    np.save('oof_nn_10fold.npy', oof_nn)
    np.save('test_nn_10fold.npy', test_nn)
    print("Đã lưu oof_nn_10fold.npy và test_nn_10fold.npy!", flush=True)
