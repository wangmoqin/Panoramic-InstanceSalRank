import scipy.stats as sc
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import time
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torch.optim.swa_utils import AveragedModel
from data.dataset2 import JsonDataset
from models.model2 import Transformerrank

image_root_train = r""
image_root_val = r""
annotation_file_train = r""
annotation_file_val = r""

transformer_args = {
    "d_model": 512, "nhead": 8, "num_encoder_layers": 3, "num_decoder_layers": 3,
    "dim_feedforward": 2048, "dropout": 0.1, "activation": "gelu",
    "normalize_before": True, "return_intermediate_dec": False
}
gcn_in_features = 512
gcn_out_features = 512
drop_rate = 0.1

batch_size = 2
accumulation_steps = 4
epochs = 100
aux_weight = 0.4
early_stop_patience = 200


class ListMLELoss(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, preds, target_ranks, padding_mask):
        valid_mask = ~padding_mask
        target_ranks_safe = target_ranks.clone()
        target_ranks_safe[~valid_mask] = 1e4

        preds_safe = preds.clone()
        preds_safe[~valid_mask] = -1e4

        _, sort_indices = torch.sort(target_ranks_safe, dim=1, descending=False)

        sorted_preds = torch.gather(preds_safe, 1, sort_indices)
        sorted_mask = torch.gather(valid_mask, 1, sort_indices)

        max_pred = sorted_preds.max(dim=1, keepdim=True)[0]
        shifted_preds = sorted_preds - max_pred

        exp_preds = torch.exp(shifted_preds) * sorted_mask.float()
        sum_exp_preds = torch.flip(torch.cumsum(torch.flip(exp_preds, dims=[1]), dim=1), dims=[1])

        log_sum_exp = torch.log(sum_exp_preds + 1e-8) + max_pred

        loss_matrix = sorted_preds - log_sum_exp
        loss = - (loss_matrix * sorted_mask.float()).sum() / (sorted_mask.float().sum() + 1e-6)
        return loss


class LightweightPairwiseLoss(nn.Module):
    def __init__(self, margin=0.1):
        super().__init__()
        self.margin = margin

    def forward(self, preds, target, mask=None):
        valid_mask = (target != -1)
        if mask is not None:
            valid_mask = valid_mask & (~mask)

        pred_diff = preds.unsqueeze(2) - preds.unsqueeze(1)

        pair_mask = (target.unsqueeze(2) < target.unsqueeze(1))

        valid_pair_mask = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
        final_mask = pair_mask & valid_pair_mask

        if final_mask.sum() == 0:
            return torch.tensor(0.0, device=preds.device, requires_grad=True)

        base_loss = F.relu(self.margin - pred_diff)

        loss = (base_loss * final_mask).sum() / (final_mask.sum() + 1.0)

        return loss


class ListwiseCrossEntropyLoss(nn.Module):
    def __init__(self, temperature=1.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, pred_scores, gt_ranks, mask=None):
        pred_scores = pred_scores.float()
        min_value = -1e4

        if mask is not None:
            pred_scores = pred_scores.masked_fill(mask, min_value)

        pred_log_probs = F.log_softmax(pred_scores / self.temperature, dim=1)

        valid_mask = (gt_ranks != -1)
        target_logits = torch.zeros_like(pred_scores)
        target_logits[valid_mask] = (11.0 - gt_ranks[valid_mask].float())
        target_logits[~valid_mask] = min_value

        target_probs = F.softmax(target_logits, dim=1)
        loss = -torch.sum(target_probs * pred_log_probs, dim=1)
        return loss.mean()


def gather_topk(tensor, topk_idx):
    if tensor is None: return None
    topk_idx = topk_idx.long()
    B, K = topk_idx.shape
    max_index = tensor.shape[1] - 1
    topk_idx = topk_idx.clamp(min=0, max=max_index)

    if tensor.dim() == 2:
        return tensor.gather(1, topk_idx)
    else:
        expand_shape = [B, K] + list(tensor.shape[2:])
        idx_expanded = topk_idx.unsqueeze(-1).expand(*expand_shape)
        return tensor.gather(1, idx_expanded)


def evaluate(model, dataloader, criterion_listmle, device):
    model.eval()
    total_loss = 0.0

    SOR_norm_list, MAE_pixel_list = [], []
    SEG_THRESHOLD = 0.5

    print("Running Strict Pixel-Level Validation...")
    with torch.no_grad():
        for batch in dataloader:
            image, proposals, ranks, padding_mask, masks = [x.to(device) for x in batch]

            outputs = model(proposals, image, padding_mask, masks, gt_ranks=None)

            if len(outputs) == 5:
                hs_full, hs_all, topk_idx, scores, _ = outputs
                hs_sel = hs_full.squeeze(-1)
                selected_gt = gather_topk(ranks, topk_idx).squeeze(-1)
                mask_topk = gather_topk(padding_mask, topk_idx).squeeze(-1)

                loss = criterion_listmle(hs_sel, selected_gt, mask_topk)
            else:
                scores = outputs[3]
                loss = criterion_listmle(scores, ranks, padding_mask)
                topk_idx = None

            total_loss += loss.item()

            if topk_idx is None:
                continue

            B, N = ranks.shape
            H, W = masks.shape[-2], masks.shape[-1]

            for b in range(B):
                all_ranks_b = ranks[b].cpu().numpy().flatten()
                all_masks_b = masks[b].cpu().numpy()
                valid_mask = (all_ranks_b != -1)

                if valid_mask.sum() < 2:
                    continue

                gt_ranks_valid = all_ranks_b[valid_mask]
                gt_masks_valid = all_masks_b[valid_mask]

                current_topk_indices = topk_idx[b].long().cpu().numpy()
                pred_scores_k = hs_full[b].detach().squeeze(-1).cpu().numpy().flatten()

                full_pred_scores = np.full(N, -1e4, dtype=np.float32)
                full_pred_scores[current_topk_indices] = pred_scores_k
                pred_scores_valid = full_pred_scores[valid_mask]

                pred_ranks_idx = sc.rankdata(-pred_scores_valid, method='ordinal')
                num_valid = len(pred_ranks_idx)

                pred_sal_map = np.zeros((H, W), dtype=np.float32)
                pred_prob_map = np.zeros((H, W), dtype=np.float32)
                gt_prob_map = np.zeros((H, W), dtype=np.float32)

                pred_draw_order = np.argsort(pred_ranks_idx)[::-1]
                gt_draw_order = np.argsort(gt_ranks_valid)[::-1]
                max_rank_scale = max(5.0, float(num_valid))

                for idx in pred_draw_order:
                    m = gt_masks_valid[idx]
                    r = pred_ranks_idx[idx]
                    pred_sal_map[m == 1] = r
                    pred_prob_map[m == 1] = (max_rank_scale - r + 1) / max_rank_scale

                for idx in gt_draw_order:
                    m = gt_masks_valid[idx]
                    r = gt_ranks_valid[idx]
                    gt_prob_map[m == 1] = (max_rank_scale - r + 1) / max_rank_scale

                pred_ranks_official = []
                for idx in range(num_valid):
                    m = gt_masks_valid[idx]
                    pix_count = m.sum()

                    pred_seg = np.where(m == 1, pred_sal_map, 0)
                    pred_pix_loc = np.where(pred_seg > 0)

                    r_official = 0
                    if len(pred_pix_loc[0]) > pix_count * SEG_THRESHOLD:
                        vals = pred_seg[pred_pix_loc[0], pred_pix_loc[1]]
                        try:
                            mode_val = sc.mode(vals, keepdims=True).mode[0]
                        except TypeError:
                            mode_val = sc.mode(vals)[0][0]
                        r_official = mode_val

                    pred_ranks_official.append(r_official)

                use_list = [i for i, (gt_r, pr_r) in enumerate(zip(gt_ranks_valid, pred_ranks_official)) if
                            gt_r > 0 and pr_r > 0]
                final_gt_ranks = [gt_ranks_valid[i] for i in use_list]
                final_pred_ranks = [pred_ranks_official[i] for i in use_list]

                if len(final_gt_ranks) > 1:
                    corr, _ = spearmanr(final_gt_ranks, final_pred_ranks)
                    if not np.isnan(corr):
                        norm_spr = (corr - (-1)) / (1 - (-1))
                        SOR_norm_list.append(norm_spr)
                elif len(final_gt_ranks) == 1:
                    SOR_norm_list.append(1.0)

                mae = mean_absolute_error(gt_prob_map.flatten(), pred_prob_map.flatten())
                MAE_pixel_list.append(mae)

    avg_loss = total_loss / max(1, len(dataloader))
    avg_SOR = float(np.mean(SOR_norm_list)) if SOR_norm_list else 0.0
    avg_MAE = float(np.mean(MAE_pixel_list)) if MAE_pixel_list else 0.0

    print(f"Val Results: Loss:{avg_loss:.4f} | Strict Norm-SOR:{avg_SOR:.4f} | Pixel-MAE:{avg_MAE:.4f}")
    model.train()

    return avg_loss, avg_SOR, avg_MAE



def train():
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataset = JsonDataset(annotation_file_train, os.path.join(image_root_train), mode='train')
    val_dataset = JsonDataset(annotation_file_val, os.path.join(image_root_val), mode='val')
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = Transformerrank(transformer_args, gcn_in_features, gcn_out_features, drop_rate).to(device)

    criterion_listmle = ListMLELoss()
    criterion_listwise = ListwiseCrossEntropyLoss(temperature=0.5)
    criterion_pairwise = LightweightPairwiseLoss(margin=0.2)

    real_backbone_params = list(model.backbone.parameters())
    backbone_param_ids = set(map(id, real_backbone_params))

    extractor_params = list(model.feature_extractor.parameters())
    extractor_param_ids = set(map(id, extractor_params))

    new_head_params = []
    standard_transformer_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) in backbone_param_ids or id(param) in extractor_param_ids:
            continue

        if 'geo_attn' in name or 'mlp' in name:
            new_head_params.append(param)
        else:
            standard_transformer_params.append(param)

    optimizer = torch.optim.AdamW([
        {'params': real_backbone_params, 'lr': 3e-5, 'weight_decay': 1e-4},
        {'params': extractor_params, 'lr': 1e-4, 'weight_decay': 1e-4},
        {'params': standard_transformer_params, 'lr': 2e-4, 'weight_decay': 1e-3},
        {'params': new_head_params, 'lr': 1e-3, 'weight_decay': 1e-3}
    ])

    ema_avg_fn = lambda averaged_model_parameter, model_parameter, num_averaged: \
        0.999 * averaged_model_parameter + 0.001 * model_parameter

    ema_model = AveragedModel(model, avg_fn=ema_avg_fn).to(device)

    warmup_epochs = 5
    scheduler_warmup = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
    scheduler_cosine = CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[scheduler_warmup, scheduler_cosine], milestones=[warmup_epochs])

    scaler = GradScaler()
    best_val_score = -1e9
    early_stop_counter = 0

    print(f"Start Training (Hybrid Loss + EMA | Warmup={warmup_epochs})...")

    for epoch in range(epochs):
        model.train()
        batch_count = 0
        epoch_loss = 0
        start_time = time.time()

        optimizer.zero_grad()

        for batch_idx, batch in enumerate(train_dataloader):
            image, proposals, ranks, padding_mask, masks = [x.to(device, non_blocking=True) for x in batch]

            with autocast():
                hs_full, hs_all, topk_idx, scores, _ = model(
                    proposals, image, padding_mask, masks, gt_ranks=None
                )

                selected_gt = gather_topk(ranks, topk_idx).squeeze(-1)
                selected_mask = gather_topk(padding_mask, topk_idx)

                hs_sel = hs_full.squeeze(-1)
                scores_sel = gather_topk(scores, topk_idx).squeeze(-1)

                loss_list = criterion_listwise(hs_sel, selected_gt, selected_mask)
                loss_pair = criterion_pairwise(hs_sel, selected_gt, selected_mask)

                loss_mle = criterion_listmle(hs_sel, selected_gt, selected_mask)
                # main_loss = criterion_listmle(hs_sel, selected_gt, selected_mask)
                main_loss = loss_mle + 0.6 * loss_pair
                aux_loss_mle = criterion_listmle(scores_sel, selected_gt, selected_mask)
                aux_loss_pair = criterion_pairwise(scores_sel, selected_gt, selected_mask)
                aux_loss = aux_loss_mle + 0.6 * aux_loss_pair
                # aux_loss = criterion_listwise(scores_sel, selected_gt, selected_mask)

                loss = (main_loss + aux_weight * aux_loss) / accumulation_steps

            if torch.isnan(loss):
                print("NaN Loss detected! Skipping batch.")
                optimizer.zero_grad()
                continue

            scaler.scale(loss).backward()

            if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(train_dataloader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

                ema_model.update_parameters(model)

            loss_val = loss.item() * accumulation_steps
            epoch_loss += loss_val
            batch_count += 1

            if batch_idx % 20 == 0:
                print(f"Epoch {epoch + 1} [{batch_idx}/{len(train_dataloader)}] "
                      f"Total:{loss_val:.4f} (Main:{main_loss.item():.4f} [MLE:{loss_mle.item():.2f} Pair:{loss_pair.item():.2f}]) ")

        avg_loss = epoch_loss / max(1, len(train_dataloader))
        transformer_lr = optimizer.param_groups[2]['lr']
        new_head_lr = optimizer.param_groups[3]['lr']

        print(
            f"Epoch {epoch + 1} Done. Loss: {avg_loss:.4f} | "
            f"Trans-LR: {transformer_lr:.6f} | NewHead-LR: {new_head_lr:.6f} | "
            f"Time: {time.time() - start_time:.2f}s"
        )

        torch.cuda.empty_cache()

        ema_model.eval()
        val_loss, val_score, val_mae = evaluate(ema_model, val_dataloader, criterion_listmle, device)

        scheduler.step()

        if val_score > best_val_score:
            print(f"New best SOR ({val_score:.4f})! Saving EMA weights...")
            best_val_score = val_score
            early_stop_counter = 0
            torch.save({
                'epoch': epoch,
                'model': ema_model.module.state_dict(),
                'best_val_score': best_val_score
            }, "model_best.pth")
        else:
            early_stop_counter += 1
            print(f"No improvement: {early_stop_counter}")

        if early_stop_counter >= early_stop_patience:
            print("Early stopping triggered.")
            break


if __name__ == "__main__":
    try:
        train()
    except RuntimeError as e:
        if 'out of memory' in str(e):
            print("OUT OF MEMORY: Try reducing 'batch_size'.")
            torch.cuda.empty_cache()
        else:
            raise e