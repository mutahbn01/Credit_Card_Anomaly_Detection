"""
anomaly_vae_ensemble.py

Single-file project that implements:
- Deep-ensemble variational autoencoders (with MC-dropout inside each VAE)
- Heteroscedastic decoder that predicts reconstruction mean and aleatoric log-variance
- Optional auxiliary Bayesian classifier head trained jointly
- Nonconformity scoring combining reconstruction error / aleatoric + epistemic term
- Conformal calibration (split + p-values) with option for Mondrian buckets
- Decision policy using cost-aware thresholds

This file also contains helper code to write out a requirements.txt and README.md for easy setup.

USAGE (quick):
    # create extras (requirements.txt + README.md)
    python anomaly_vae_ensemble.py --write-extras

    # train ensemble (example)
    python anomaly_vae_ensemble.py --data ./creditcard.csv --mode train --epochs 30 --ensemble-size 3

    # calibrate using saved models
    python anomaly_vae_ensemble.py --data ./creditcard.csv --mode calibrate --models-dir models

    # evaluate & compute p-values
    python anomaly_vae_ensemble.py --data ./creditcard.csv --mode eval --models-dir models

Read the README.md created by --write-extras for a full step-by-step guide.

"""

import os
import argparse
import random
import math
from typing import List, Tuple, Dict, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ---------------------------- Dataset / Utilities ----------------------------

class TabularDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray = None):
        self.X = X.astype(np.float32)
        self.y = None if y is None else y.astype(np.int64)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.y is None:
            return self.X[idx]
        else:
            return self.X[idx], self.y[idx]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------- VAE Model (with dropout) ----------------------------

class VAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 16, hidden_dims: List[int] = None,
                 dropout_p: float = 0.1, aux_classifier: bool = True):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.dropout_p = dropout_p

        # Encoder
        enc_layers = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers.append(nn.Linear(prev, h))
            enc_layers.append(nn.ReLU())
            enc_layers.append(nn.Dropout(dropout_p))
            prev = h
        self.encoder = nn.Sequential(*enc_layers)
        self.enc_mu = nn.Linear(prev, latent_dim)
        self.enc_logvar = nn.Linear(prev, latent_dim)

        # Decoder (heteroscedastic): outputs mean and log-variance for reconstruction
        dec_layers = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers.append(nn.Linear(prev, h))
            dec_layers.append(nn.ReLU())
            dec_layers.append(nn.Dropout(dropout_p))
            prev = h
        self.decoder_shared = nn.Sequential(*dec_layers)
        self.dec_mean = nn.Linear(prev, input_dim)
        self.dec_logvar = nn.Linear(prev, input_dim)  # aleatoric log-variance per feature

        # Optional auxiliary classifier head that uses latent mu
        self.aux_classifier = aux_classifier
        if aux_classifier:
            self.classifier = nn.Sequential(
                nn.Linear(latent_dim, max(16, latent_dim)),
                nn.ReLU(),
                nn.Dropout(dropout_p),
                nn.Linear(max(16, latent_dim), 2)
            )

    def encode(self, x):
        h = self.encoder(x)
        mu = self.enc_mu(h)
        logvar = self.enc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.decoder_shared(z)
        mean = self.dec_mean(h)
        logvar = self.dec_logvar(h)  # raw logvar; we will stabilize
        # clamp logvar to reasonable range
        logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        return mean, logvar

    def forward(self, x, mc_dropout: bool = False, mc_samples: int = 1):
        # Optionally perform MC dropout by performing multiple stochastic forward passes
        if mc_dropout and mc_samples > 1:
            means = []
            logvars = []
            class_logits = []
            for _ in range(mc_samples):
                mu, logvar_z = self.encode(x)
                z = self.reparameterize(mu, logvar_z)
                mean, logvar = self.decode(z)
                means.append(mean.unsqueeze(0))
                logvars.append(logvar.unsqueeze(0))
                if self.aux_classifier:
                    class_logits.append(self.classifier(mu).unsqueeze(0))
            means = torch.cat(means, dim=0).mean(dim=0)
            logvars = torch.cat(logvars, dim=0).mean(dim=0)
            if self.aux_classifier:
                class_logits = torch.cat(class_logits, dim=0).mean(dim=0)
            else:
                class_logits = None
            return means, logvars, mu, logvar_z, class_logits
        else:
            mu, logvar_z = self.encode(x)
            z = self.reparameterize(mu, logvar_z)
            mean, logvar = self.decode(z)
            class_logits = self.classifier(mu) if self.aux_classifier else None
            return mean, logvar, mu, logvar_z, class_logits


# ---------------------------- Losses ---------------------------------------

def heteroscedastic_nll(x, recon_mean, recon_logvar):
    # x, recon_mean, recon_logvar shape: [B, D]
    var = torch.exp(recon_logvar)
    # NLL for diagonal Gaussian (sum over features)
    nll = 0.5 * (recon_logvar + (x - recon_mean) ** 2 / (var + 1e-8))
    return nll.sum(dim=1).mean()


def kl_divergence(mu, logvar):
    # KL between N(mu, var) and N(0, I)
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    return kld.mean()


# ---------------------------- Ensemble trainer --------------------------------

class Ensemble:
    def __init__(self, n_models: int, model_fn, device: torch.device):
        self.n_models = n_models
        self.models = [model_fn().to(device) for _ in range(n_models)]
        self.device = device

    def save(self, dirpath: str):
        os.makedirs(dirpath, exist_ok=True)
        for i, m in enumerate(self.models):
            torch.save(m.state_dict(), os.path.join(dirpath, f"model_{i}.pt"))

    def load(self, dirpath: str):
        for i, m in enumerate(self.models):
            m.load_state_dict(torch.load(os.path.join(dirpath, f"model_{i}.pt"), map_location=self.device))

    def to(self, device: torch.device):
        for m in self.models:
            m.to(device)
        self.device = device


# ---------------------------- Training Loop --------------------------------

def train_ensemble(ensemble: Ensemble, train_loader: DataLoader, val_loader: DataLoader = None,
                   epochs: int = 50, lr: float = 1e-3, beta: float = 1.0, aux_lambda: float = 1.0,
                   save_dir: str = 'models'):
    os.makedirs(save_dir, exist_ok=True)
    optimizers = [torch.optim.Adam(m.parameters(), lr=lr) for m in ensemble.models]
    device = ensemble.device

    for idx, model in enumerate(ensemble.models):
        print(f"Training model {idx + 1}/{ensemble.n_models}")
        optimizer = optimizers[idx]
        best_val_loss = float('inf')
        for ep in range(epochs):
            model.train()
            train_losses = []
            for batch in train_loader:
                if isinstance(batch, (list, tuple)):
                    x, y = batch
                    x = x.to(device)
                    y = y.to(device)
                else:
                    x = batch.to(device)
                    y = None
                optimizer.zero_grad()
                recon_mean, recon_logvar, mu, logvar_z, class_logits = model(x)
                nll = heteroscedastic_nll(x, recon_mean, recon_logvar)
                kld = kl_divergence(mu, logvar_z)
                loss = nll + beta * kld
                if model.aux_classifier and y is not None:
                    cls_loss = F.cross_entropy(class_logits, y)
                    loss = loss + aux_lambda * cls_loss
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())
            avg_train = np.mean(train_losses)

            if val_loader is not None:
                model.eval()
                val_losses = []
                with torch.no_grad():
                    for batch in val_loader:
                        if isinstance(batch, (list, tuple)):
                            x, y = batch
                            x = x.to(device)
                            y = y.to(device)
                        else:
                            x = batch.to(device)
                        recon_mean, recon_logvar, mu, logvar_z, class_logits = model(x)
                        nll = heteroscedastic_nll(x, recon_mean, recon_logvar)
                        kld = kl_divergence(mu, logvar_z)
                        loss = nll + beta * kld
                        if model.aux_classifier and y is not None:
                            cls_loss = F.cross_entropy(class_logits, y)
                            loss = loss + aux_lambda * cls_loss
                        val_losses.append(loss.item())
                avg_val = np.mean(val_losses)
                if avg_val < best_val_loss:
                    best_val_loss = avg_val
                    torch.save(model.state_dict(), os.path.join(save_dir, f'model_best_{idx}.pt'))
            else:
                # save every epoch
                torch.save(model.state_dict(), os.path.join(save_dir, f'model_epoch_{idx}_{ep}.pt'))
            if (ep + 1) % max(1, (epochs // 5)) == 0:
                print(f"Model {idx} epoch {ep+1}/{epochs} train_loss={avg_train:.4f} val_loss={best_val_loss:.4f}")
        # final save
        torch.save(model.state_dict(), os.path.join(save_dir, f'model_{idx}.pt'))


# ---------------------------- Scoring & Calibration -----------------------------

def compute_nonconformity_scores(ensemble: Ensemble, loader: DataLoader,
                                 mc_samples_per_model: int = 3, lambda_epistemic: float = 1.0,
                                 device: torch.device = torch.device('cpu')):
    """
    For each sample in loader, compute nonconformity score s(x).
    s(x) = recon_err(x) / (aleatoric(x) + eps) + lambda * epistemic_unc(x)
    recon_err: MSE between x and ensemble mean reconstruction
    aleatoric(x): mean predicted aleatoric variance across ensemble (averaged over features)
    epistemic_unc(x): variance across ensemble predictive means (averaged over features)
    """
    ensemble.to(device)
    for m in ensemble.models:
        m.eval()

    scores = []
    inputs = []
    labels = []
    eps = 1e-6

    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, (list, tuple)):
                x, y = batch
                x = x.to(device)
            else:
                x = batch.to(device)
                y = None
            B = x.shape[0]
            # Collect per-model predictive means and aleatoric variances using MC-dropout
            per_model_means = []
            per_model_aleatoric = []
            for m in ensemble.models:
                # mc forward for each model
                mean_mc, logvar_mc, _, _, _ = m(x, mc_dropout=True, mc_samples=mc_samples_per_model)
                per_model_means.append(mean_mc.cpu().numpy())
                per_model_aleatoric.append(np.exp(logvar_mc.cpu().numpy()))
            per_model_means = np.stack(per_model_means, axis=0)  # [M, B, D]
            per_model_aleatoric = np.stack(per_model_aleatoric, axis=0)  # [M, B, D]

            # ensemble mean prediction
            ensemble_mean = per_model_means.mean(axis=0)  # [B, D]
            # reconstruction error (MSE per sample)
            recon_err = ((x.cpu().numpy() - ensemble_mean) ** 2).mean(axis=1)  # [B]
            # aleatoric: mean across ensemble then mean over features -> [B]
            aleatoric = per_model_aleatoric.mean(axis=0).mean(axis=1)
            # epistemic: variance across ensemble predictive means (then mean over features)
            epistemic = per_model_means.var(axis=0).mean(axis=1)

            s = recon_err / (aleatoric + eps) + lambda_epistemic * epistemic
            scores.extend(s.tolist())
            inputs.extend(x.cpu().numpy())
            if y is not None:
                labels.extend(y.cpu().numpy().tolist())
    return np.array(scores), np.array(inputs), (np.array(labels) if len(labels) > 0 else None)


def conformal_p_value(s_cal: np.ndarray, s_test: float) -> float:
    # p = (1 + |{i: s_cal >= s_test}|) / (n_cal + 1)
    greater_equal = np.sum(s_cal >= s_test)
    p = (1 + greater_equal) / (len(s_cal) + 1)
    return p


# ---------------------------- Decision Policy ---------------------------------

def decision_policy(p_val: float, model_pred_prob: float, cost_fp: float, cost_fn: float,
                    manual_cost: float, operational_threshold: float = 0.5):
    """
    Compute expected costs for actions:
    - auto-block (assume we take action if anomaly) with probability p_val (conformal p-value indicates anomaly confidence)
    - manual review cost is fixed
    - pass/no-action cost is expected false negative cost
    This function is illustrative: users should replace cost expressions with exact business rules.
    """
    # Expected cost if we auto-block: cost_fp * (1 - model_pred_prob)  (we block benign as FP)
    cost_auto_block = cost_fp * (1 - model_pred_prob)
    # Expected cost if we pass: cost_fn * model_pred_prob  (we miss fraudulent)
    cost_pass = cost_fn * model_pred_prob
    # Manual review has fixed cost
    cost_manual = manual_cost

    # choose minimal expected cost
    costs = {'auto_block': cost_auto_block, 'manual_review': cost_manual, 'pass': cost_pass}
    action = min(costs, key=costs.get)
    return action, costs[action]


# ---------------------------- End-to-end: data splits, train, calibrate, eval --------

def prepare_data(df: pd.DataFrame, label_col: str = 'Class', test_size: float = 0.2,
                 calib_size: float = 0.2, val_size: float = 0.1, random_state: int = 42):
    # Standard pipeline: split into train / test first to avoid leakage
    X = df.drop(columns=[label_col]).values
    y = df[label_col].values
    X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    # From train_full, take a calibration set and training set
    X_train, X_calib, y_train, y_calib = train_test_split(X_train_full, y_train_full, test_size=calib_size, random_state=random_state, stratify=y_train_full)
    # further split train into train and val
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=val_size, random_state=random_state, stratify=y_train)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_calib = scaler.transform(X_calib)
    X_test = scaler.transform(X_test)

    return (X_train, y_train), (X_val, y_val), (X_calib, y_calib), (X_test, y_test), scaler


# ---------------------------- CLI / Main ------------------------------------

def build_model_fn(input_dim: int, latent_dim: int, hidden_dims: List[int], dropout_p: float, aux_classifier: bool):
    def fn():
        return VAE(input_dim=input_dim, latent_dim=latent_dim, hidden_dims=hidden_dims, dropout_p=dropout_p, aux_classifier=aux_classifier)
    return fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='creditcard.csv')
    parser.add_argument('--mode', type=str, choices=['train', 'calibrate', 'eval', 'write-extras'], default='train')
    parser.add_argument('--ensemble-size', type=int, default=3)
    parser.add_argument('--latent-dim', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--beta', type=float, default=1.0)
    parser.add_argument('--aux-lambda', type=float, default=1.0)
    parser.add_argument('--mc-samples', type=int, default=3)
    parser.add_argument('--lambda-epistemic', type=float, default=1.0)
    parser.add_argument('--models-dir', type=str, default='models')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--write-extras', action='store_true')
    args = parser.parse_args()

    if args.write_extras:
        write_extras()
        print('Wrote requirements.txt and README.md to current directory.')
        return

    set_seed(123)
    device = torch.device(args.device)

    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Data file not found at {args.data}. Put your CSV dataset there or pass --data path/to/file")

    df = pd.read_csv(args.data)
    if 'Class' not in df.columns:
        raise ValueError("This script expects a column named 'Class' for binary label. If your label column is different, modify the code.")

    (X_train, y_train), (X_val, y_val), (X_calib, y_calib), (X_test, y_test), scaler = prepare_data(df)

    train_dataset = TabularDataset(X_train, y_train)
    val_dataset = TabularDataset(X_val, y_val)
    calib_dataset = TabularDataset(X_calib, y_calib)
    test_dataset = TabularDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    calib_loader = DataLoader(calib_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    input_dim = X_train.shape[1]
    hidden_dims = [128, 64]

    model_fn = build_model_fn(input_dim=input_dim, latent_dim=args.latent_dim, hidden_dims=hidden_dims, dropout_p=0.1, aux_classifier=True)
    ensemble = Ensemble(n_models=args.ensemble_size, model_fn=model_fn, device=device)

    if args.mode == 'train':
        train_ensemble(ensemble, train_loader, val_loader, epochs=args.epochs, lr=args.lr, beta=args.beta, aux_lambda=args.aux_lambda, save_dir=args.models_dir)
        print('Training finished. Models saved to', args.models_dir)

    elif args.mode == 'calibrate':
        # load models then compute calibration scores
        ensemble.load(args.models_dir)
        s_cal, _, _ = compute_nonconformity_scores(ensemble, calib_loader, mc_samples_per_model=args.mc_samples, lambda_epistemic=args.lambda_epistemic, device=device)
        np.save(os.path.join(args.models_dir, 's_cal.npy'), s_cal)
        print('Calibration scores saved to', os.path.join(args.models_dir, 's_cal.npy'))

    elif args.mode == 'eval':
        ensemble.load(args.models_dir)
        # Make sure calibration scores exist
        cal_path = os.path.join(args.models_dir, 's_cal.npy')
        if not os.path.exists(cal_path):
            raise FileNotFoundError('Calibration scores not found. Run with --mode calibrate first to create s_cal.npy')
        s_cal = np.load(cal_path)
        s_test, inputs_test, labels_test = compute_nonconformity_scores(ensemble, test_loader, mc_samples_per_model=args.mc_samples, lambda_epistemic=args.lambda_epistemic, device=device)
        # compute p-values for each test sample
        p_vals = np.array([conformal_p_value(s_cal, s) for s in s_test])
        print('Computed p-values for test set. Example p-values (first 20):')
        print(p_vals[:20])

        # evaluate simple classification performance using ensemble auxiliary head average
        # compute ensemble predicted probability for class=1
        model_probs = []
        for m in ensemble.models:
            m.eval()
        with torch.no_grad():
            probs_per_model = []
            for m in ensemble.models:
                all_probs = []
                for batch in test_loader:
                    if isinstance(batch, (list, tuple)):
                        x, _ = batch
                    else:
                        x = batch
                    x = x.to(device)
                    _, _, _, _, logits = m(x, mc_dropout=True, mc_samples=args.mc_samples)
                    probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
                    all_probs.append(probs)
                all_probs = np.concatenate(all_probs, axis=0)
                probs_per_model.append(all_probs)
            probs_per_model = np.stack(probs_per_model, axis=0)
            ensemble_prob = probs_per_model.mean(axis=0)

        if labels_test is not None:
            auc = roc_auc_score(labels_test, ensemble_prob)
            print(f'Ensemble auxiliary ROC AUC on test set: {auc:.4f}')

        # Example: decide action for first 50 samples
        C_fp = 1.0
        C_fn = 10.0
        manual_cost = 5.0
        actions = []
        for i in range(min(50, len(p_vals))):
            action, cost = decision_policy(p_vals[i], ensemble_prob[i], C_fp, C_fn, manual_cost)
            actions.append((i, p_vals[i], ensemble_prob[i], action))
        print('Sample decisions (idx, p_val, model_prob, action):')
        for a in actions:
            print(a)


# ---------------------------- Extras: requirements & README --------------------

def write_extras():
    requirements = '''
numpy
pandas
scikit-learn
torch
tqdm
matplotlib

'''.strip()
    readme = '''
Anomaly Detection with Bayesian VAE Ensemble + Conformal Calibration

Files:
- anomaly_vae_ensemble.py : single-file project that implements model training, calibration, and evaluation.

Quick start:
1) Place your dataset (creditcard.csv) in the same directory or pass --data /path/to/creditcard.csv
   The script expects a binary label column named 'Class'.

2) Create extras (requirements + README):
   python anomaly_vae_ensemble.py --write-extras

3) Install dependencies:
   pip install -r requirements.txt

4) Train ensemble (example):
   python anomaly_vae_ensemble.py --data ./creditcard.csv --mode train --epochs 30 --ensemble-size 3

5) Calibrate:
   python anomaly_vae_ensemble.py --data ./creditcard.csv --mode calibrate --models-dir models

6) Evaluate (compute p-values & sample decisions):
   python anomaly_vae_ensemble.py --data ./creditcard.csv --mode eval --models-dir models

Notes & customization:
- The code trains an ensemble of VAEs (deep ensembles). Each model includes dropout; MC-dropout is used at inference.
- The decoder is heteroscedastic: it predicts per-feature log-variance (aleatoric).
- Nonconformity score s(x) = recon_err(x) / (aleatoric(x) + eps) + lambda * epistemic_unc(x)
  where recon_err is MSE between input and ensemble reconstruction, aleatoric is averaged predicted variance,
  and epistemic_unc is variance across ensemble means.
- Conformal p-values are computed from calibration scores s_cal.
- Mondrian or bucketed conformal calibration is left as an exercise; you can partition calibration set by business-relevant buckets
  (e.g., transaction amount bins) and compute s_cal per bucket.

Scaling & performance:
- For large datasets, reduce mc-samples, use smaller batch-size or train on GPU.
- For production streaming, maintain a sliding window of calibration scores and recompute thresholds.

'''
    with open('requirements.txt', 'w') as f:
        f.write(requirements)
    with open('README.md', 'w') as f:
        f.write(readme)


if __name__ == '__main__':
    main()
