import copy
from typing import Optional, List
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, Tensor
from torchvision.ops import roi_align
from torchvision.models import resnet50
import timm
from transformers import CLIPVisionModel
from torchvision.ops import roi_align


class FixedSinusoidalEncoding(nn.Module):
    def __init__(self, d_model=512, temperature=10000.0):
        super().__init__()
        self.d_model = d_model
        self.temperature = temperature

        self.num_coords = 5

        self.dim_per_coord = (d_model // self.num_coords) // 2 * 2

    def forward(self, coords):
        B, N, _ = coords.shape

        dim_t = torch.arange(self.dim_per_coord // 2, dtype=torch.float32, device=coords.device)
        dim_t = self.temperature ** (2 * dim_t / self.dim_per_coord)

        pos_enc = []
        for i in range(self.num_coords):
            coord = coords[:, :, i].unsqueeze(-1)
            pos_x = coord / dim_t

            pos_enc.append(torch.sin(pos_x))
            pos_enc.append(torch.cos(pos_x))

        pos_embed = torch.cat(pos_enc, dim=-1)


        pad_dim = self.d_model - pos_embed.shape[-1]
        if pad_dim > 0:
            pos_embed = F.pad(pos_embed, (0, pad_dim))

        return pos_embed


class MaskedRoIFeatureExtractor(nn.Module):
    def __init__(self, target_dim=512, spatial_scale=1.0 / 8.0):
        super().__init__()
        self.spatial_scale = spatial_scale

    def forward(self, global_feats, boxes, masks, padding_mask=None):
        B, C, Hf, Wf = global_feats.shape
        _, K, _, _ = masks.shape

        batch_indices = torch.arange(B, device=boxes.device).view(-1, 1, 1).expand(B, K, 1)
        roi_boxes = torch.cat([batch_indices, boxes], dim=-1).view(-1, 5)  # [B*K, 5]

        bbox_feats = roi_align(global_feats, roi_boxes, output_size=(1, 1), spatial_scale=self.spatial_scale)
        bbox_feats = bbox_feats.view(B, K, C)  # [B, K, 512]

        masks_resized = F.interpolate(
            masks.flatten(0, 1).unsqueeze(1),
            size=(Hf, Wf),
            mode='bilinear',
            align_corners=False
        ).view(B, K, Hf, Wf)

        mask_area = masks_resized.sum(dim=(2, 3)).clamp(min=1e-6).unsqueeze(-1)

        mask_feats = torch.einsum('bchw,bkhw->bkc', global_feats, masks_resized)
        mask_feats = mask_feats / mask_area  # [B, K, 512]

        visual_tokens = mask_feats + bbox_feats  # [B, K, 512]

        if padding_mask is not None:
            visual_tokens = visual_tokens.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return visual_tokens


class TopKQuerySelector(nn.Module):
    def __init__(self, d_model=512, k=25):
        super().__init__()
        self.k = k
        self.norm = nn.LayerNorm(d_model)
        self.score = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, memory, pos_embed, padding_mask, gt_ranks=None):

        feat = memory + pos_embed
        raw_scores = self.score(feat).squeeze(-1)  # [Seq_all, B]
        if padding_mask is not None:
            raw_scores = raw_scores.masked_fill(padding_mask.transpose(0, 1), -1e4)

        _, topk_idx = torch.topk(raw_scores, self.k, dim=0)

        idx_expanded = topk_idx.unsqueeze(-1).expand(-1, -1, memory.size(-1))

        tgt_select = torch.gather(memory, dim=0, index=idx_expanded)  # [K, B, C]
        query_select = torch.gather(pos_embed, dim=0, index=idx_expanded)  # [K, B, C]

        selected_scores = torch.gather(raw_scores, dim=0, index=topk_idx).unsqueeze(-1)
        probs = torch.sigmoid(selected_scores)

        tgt = self.norm(tgt_select * probs)


        selected_mask = None
        if padding_mask is not None:

            topk_idx_b = topk_idx.transpose(0, 1)
            selected_mask = torch.gather(padding_mask, dim=1, index=topk_idx_b)

        return tgt, query_select, topk_idx, raw_scores, selected_mask


class GatedSemanticFusion(nn.Module):
    def __init__(self, d_model, d_semantic):
        super().__init__()
        self.semantic_proj = nn.Linear(d_semantic, d_model) if d_semantic != d_model else nn.Identity()

        self.gate_fc = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )

        self.fusion_norm = nn.LayerNorm(d_model)

    def forward(self, visual_tokens, semantic_tokens):

        sem_feats = self.semantic_proj(semantic_tokens)

        concat_feats = torch.cat([visual_tokens, sem_feats], dim=-1)
        gate = self.gate_fc(concat_feats)

        fused_tokens = visual_tokens + gate * sem_feats

        return self.fusion_norm(fused_tokens)

class GeometryBiasedAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)

        self.geo_bias = nn.Sequential(
            nn.Linear(2, 16),
            nn.GELU(),
            nn.Linear(16, 1)
        )

    def forward(self, x, geo_matrix, mask=None):
        B, K, C = x.shape
        qkv = self.qkv(x).reshape(B, K, 3, C).permute(2, 0, 1, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) / (C ** 0.5)

        bias = self.geo_bias(geo_matrix).squeeze(-1)
        bias = torch.tanh(bias) * 3.0
        attn = attn + bias

        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(1).unsqueeze(2)

            fill_value = torch.finfo(attn.dtype).min / 2
            attn = attn.masked_fill(mask == 0, fill_value)

        attn = attn.softmax(dim=-1)
        out = (attn @ v)
        return self.proj(out) + x
class Transformerrank(nn.Module):
    def __init__(self, transformer_args, gcn_in_features=None, gcn_out_features=None, drop_rate=0.1):
        super(Transformerrank, self).__init__()
        self.d_model = transformer_args["d_model"]

        target_img_size = (448, 896)
        patch_size = 4
        new_grid_size = (target_img_size[0] // patch_size, target_img_size[1] // patch_size)

        self.backbone = timm.create_model(
            'swin_base_patch4_window7_224_in22k',
            pretrained=False,
            img_size=target_img_size
        )

        url = "https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window7_224_22k.pth"
        checkpoint = torch.hub.load_state_dict_from_url(url, map_location='cpu')
        state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint

        if 'absolute_pos_embed' in state_dict:
            pos_embed = state_dict['absolute_pos_embed']
            old_grid_size = int(pos_embed.shape[1] ** 0.5)

            dim = pos_embed.shape[-1]
            pos_embed = pos_embed.reshape(1, old_grid_size, old_grid_size, dim).permute(0, 3, 1, 2)

            pos_embed = F.interpolate(
                pos_embed,
                size=new_grid_size,
                mode='bilinear',
                align_corners=False
            )

            pos_embed = pos_embed.permute(0, 2, 3, 1).flatten(1, 2)
            state_dict['absolute_pos_embed'] = pos_embed

        keys_to_delete = [k for k in state_dict.keys() if 'attn_mask' in k]
        for k in keys_to_delete:
            del state_dict[k]


        msg = self.backbone.load_state_dict(state_dict, strict=False)
        print(f"Backbone load status: {msg}")


        for param in self.backbone.parameters():
            param.requires_grad = True

        self.fpn_proj1 = nn.Conv2d(256, self.d_model, kernel_size=1)
        self.fpn_proj2 = nn.Conv2d(512, self.d_model, kernel_size=1)
        self.fpn_proj3 = nn.Conv2d(1024, self.d_model, kernel_size=1)

        self.feature_extractor = MaskedRoIFeatureExtractor(target_dim=self.d_model, spatial_scale=1.0 / 8.0)
        self.pos_encoder = FixedSinusoidalEncoding(d_model=self.d_model)

        self.clip_model = CLIPVisionModel.from_pretrained("./clip_local")

        for param in self.clip_model.parameters():
            param.requires_grad = False

        self.clip_proj = nn.Sequential(
            nn.Linear(self.clip_model.config.hidden_size, 256),
            nn.LayerNorm(256),
            nn.GELU()
        )
        self.saliency_prior = nn.Parameter(torch.randn(1, 1, 256))
        nn.init.normal_(self.saliency_prior, std=0.02)

        self.gated_fusion = GatedSemanticFusion(d_model=self.d_model, d_semantic=257)
        self.fusion_norm2 = nn.LayerNorm(self.d_model)
        self.fusion_ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 4),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(self.d_model * 4, self.d_model)
        )
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.register_buffer("clip_mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer("clip_std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))
        self.transformer = Transformer(**transformer_args)


    def compute_spherical_coords(self, masks, boxes):
        B, N, H, W = masks.shape
        box_cx = (boxes[:, :, 0] + boxes[:, :, 2]) / 2.0
        box_cy = (boxes[:, :, 1] + boxes[:, :, 3]) / 2.0
        theta = (box_cx / W) * 2 * np.pi - np.pi
        phi = np.pi / 2 - (box_cy / H) * np.pi
        X = torch.cos(phi) * torch.cos(theta)
        Y = torch.cos(phi) * torch.sin(theta)
        Z = torch.sin(phi)
        w_norm = (boxes[:, :, 2] - boxes[:, :, 0]) / W
        h_norm = (boxes[:, :, 3] - boxes[:, :, 1]) / H
        return torch.stack([X, Y, Z, w_norm, h_norm], dim=-1)

    def forward(self, proposals, images, padding_mask, masks, gt_ranks=None):
        x = self.backbone.patch_embed(images)
        if self.backbone.absolute_pos_embed is not None:
            x = x + self.backbone.absolute_pos_embed
        x = self.backbone.pos_drop(x)

        outs = []
        for i, layer in enumerate(self.backbone.layers):
            x = layer(x)

            if i in [0, 1, 3]:
                outs.append(x)

        x1_seq, x2_seq, x3_seq = outs
        x3_seq = self.backbone.norm(x3_seq)

        B = images.shape[0]

        #tiny&small
        # f1 = x1_seq.reshape(B, 56, 112, 192).permute(0, 3, 1, 2).contiguous()  # [B, 192, 56, 112]
        # f2 = x2_seq.reshape(B, 28, 56, 384).permute(0, 3, 1, 2).contiguous()  # [B, 384, 28, 56]
        # f3 = x3_seq.reshape(B, 14, 28, 768).permute(0, 3, 1, 2).contiguous()  # [B, 768, 14, 28]
        #base
        f1 = x1_seq.reshape(B, 56, 112, 256).permute(0, 3, 1, 2).contiguous()  # [B, 256, 56, 112]
        f2 = x2_seq.reshape(B, 28, 56, 512).permute(0, 3, 1, 2).contiguous()  # [B, 512, 28, 56]
        f3 = x3_seq.reshape(B, 14, 28, 1024).permute(0, 3, 1, 2).contiguous()  # [B, 1024, 14, 28]

        p3 = self.fpn_proj3(f3)

        p2 = self.fpn_proj2(f2) + F.interpolate(p3, size=(28, 56), mode='bilinear', align_corners=False)

        p1 = self.fpn_proj1(f1) + F.interpolate(p2, size=(56, 112), mode='bilinear', align_corners=False)

        global_feats = p1

        visual_tokens = self.feature_extractor(global_feats, proposals, masks, padding_mask)
    # ===============================================================
        B, K, _ = proposals.shape
        batch_indices = torch.arange(B, device=images.device).view(-1, 1, 1).expand(B, K, 1)
        roi_boxes = torch.cat([batch_indices, proposals], dim=-1).view(-1, 5)  # [B*K, 5]
        flat_mask = padding_mask.view(-1)
        valid_idx = (~flat_mask).nonzero(as_tuple=True)[0]
        valid_roi_boxes = roi_boxes[valid_idx]
        clip_patches = roi_align(images, valid_roi_boxes, output_size=(224, 224), spatial_scale=1.0)
        clip_patches = clip_patches * self.imagenet_std + self.imagenet_mean
        clip_patches = (clip_patches - self.clip_mean) / self.clip_std
        with torch.no_grad():
            clip_outputs = self.clip_model(pixel_values=clip_patches)
            valid_semantic_feats = clip_outputs.pooler_output

        valid_semantic_feats = self.clip_proj(valid_semantic_feats)

        semantic_feats = torch.zeros((B * K, 256), dtype=valid_semantic_feats.dtype, device=images.device)
        semantic_feats[valid_idx] = valid_semantic_feats
        semantic_feats = semantic_feats.view(B, K, 256)

        normalized_semantic = F.normalize(semantic_feats, p=2, dim=-1)
        normalized_prior = F.normalize(self.saliency_prior, p=2, dim=-1)
        zero_shot_score = torch.sum(normalized_semantic * normalized_prior, dim=-1, keepdim=True)
        zero_shot_score = zero_shot_score.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        enhanced_semantic = torch.cat([semantic_feats, zero_shot_score], dim=-1)
        visual_tokens = self.gated_fusion(visual_tokens, enhanced_semantic)
    # ===============================================================
        coords = self.compute_spherical_coords(masks, proposals)
        pos_tokens = self.pos_encoder(coords)

        output, hs_all, topk_idx, scores, memory = self.transformer(
            src=visual_tokens,
            pos_embed=pos_tokens,
            padding_mask=padding_mask,
            coords=coords,
            gt_ranks=gt_ranks
        )

        return output, hs_all, topk_idx, scores, memory

class Transformer(nn.Module):
    def __init__(self, d_model=512, nhead=8, num_encoder_layers=6,
                 num_decoder_layers=6, dim_feedforward=2048, dropout=0.1,
                 activation="gelu", normalize_before=False,
                 return_intermediate_dec=False):
        super().__init__()

        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, activation, normalize_before)
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, activation, normalize_before)
        decoder_norm = nn.LayerNorm(d_model)
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm,
                                          return_intermediate=return_intermediate_dec)

        self.coord_proj = nn.Sequential(
            nn.Linear(5, 64),
            nn.LayerNorm(64),
            nn.GELU()
        )
        self.geo_attn = GeometryBiasedAttention(d_model)
        # self.rel_geo_proj = nn.Sequential(
        #     nn.Linear(2, 32),
        #     nn.LayerNorm(32),
        #     nn.GELU()
        # )
        self.mlp = nn.Sequential(
            nn.Linear(d_model + 64, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model // 2, 1)
        )

        self.topk_selector = TopKQuerySelector(d_model=d_model, k=25)

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1: nn.init.xavier_uniform_(p)

    def forward(self, src, pos_embed, padding_mask, coords,gt_ranks=None):

        src = src.permute(1, 0, 2)
        pos_embed = pos_embed.permute(1, 0, 2)

        memory = self.encoder(src, src_key_padding_mask=padding_mask, pos=pos_embed)

        tgt, query_embed, topk_idx, scores, selected_mask = self.topk_selector(memory, pos_embed, padding_mask,
                                                                               gt_ranks=gt_ranks)

        hs = self.decoder(
            tgt,
            memory,
            memory_key_padding_mask=padding_mask,
            tgt_key_padding_mask=selected_mask,
            pos=pos_embed,
            query_pos=query_embed
        )

        hs_all = hs.permute(0, 2, 1, 3)  # [Layers, B, K_sel, C]
        hs_final = hs[-1].permute(1, 0, 2)  # [B, K_sel, C]
        topk_idx_b = topk_idx.transpose(0, 1)
        idx_expanded_coords = topk_idx_b.unsqueeze(-1).expand(-1, -1, coords.size(-1))
        selected_coords = torch.gather(coords, dim=1, index=idx_expanded_coords)  # [B, K_sel, 5]

        coords_projected = self.coord_proj(selected_coords)  # [B, K_sel, 64]


        xyz = selected_coords[..., :3]  # [B, K_sel, 3]
        wh = selected_coords[..., 3:5]  # [B, K_sel, 2]
        area = wh[..., 0] * wh[..., 1]  # [B, K_sel]

        dist_sq = torch.sum((xyz.unsqueeze(2) - xyz.unsqueeze(1)) ** 2, dim=-1)
        area_i = area.unsqueeze(2)
        area_j = area.unsqueeze(1)
        area_sim = torch.min(area_i, area_j) / (torch.max(area_i, area_j) + 1e-6)

        rel_geo_matrix = torch.stack([dist_sq, area_sim], dim=-1)  # [B, K_sel, K_sel, 2]
        refined_hs = self.geo_attn(hs_final, rel_geo_matrix, mask=selected_mask)
        refined_hs_merged = refined_hs.mean(dim=1)
        fused_features = torch.cat([refined_hs_merged, coords_projected], dim=-1)  # [B, K_sel, 576]
        output = self.mlp(fused_features)

        return output, hs_all, topk_idx.transpose(0, 1), scores.transpose(0, 1), memory.permute(1, 2, 0)



# ...
# ...
class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.norm = norm

    def forward(self, src, mask=None, src_key_padding_mask=None, pos=None):
        output = src
        for layer in self.layers:
            output = layer(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask, pos=pos)
        if self.norm is not None: output = self.norm(output)
        return output


class TransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None,
                memory_key_padding_mask=None, pos=None, query_pos=None):
        output = tgt
        intermediate = []
        for layer in self.layers:
            output = layer(output, memory, tgt_mask=tgt_mask, memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask, memory_key_padding_mask=memory_key_padding_mask,
                           pos=pos, query_pos=query_pos)
            if self.return_intermediate: intermediate.append(self.norm(output))
        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop();
                intermediate.append(output)
        if self.return_intermediate: return torch.stack(intermediate)
        return output.unsqueeze(0)


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=1024, dropout=0.1, activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model);
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout);
        self.dropout2 = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation);
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]): return tensor if pos is None else tensor + pos

    def forward_post(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        q = k = self.with_pos_embed(src, pos)
        src2 = self.self_attn(q, k, value=src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2);
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2);
        src = self.norm2(src)
        return src

    def forward_pre(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        src2 = self.norm1(src);
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.self_attn(q, k, value=src2, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2);
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src

    def forward(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        if self.normalize_before: return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=1024, dropout=0.1, activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model);
        self.norm2 = nn.LayerNorm(d_model);
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout);
        self.dropout2 = nn.Dropout(dropout);
        self.dropout3 = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation);
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]): return tensor if pos is None else tensor + pos

    def forward_post(self, tgt, memory, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None,
                     memory_key_padding_mask=None, pos=None, query_pos=None):
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2);
        tgt = self.norm1(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt, query_pos), key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask, key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2);
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2);
        tgt = self.norm3(tgt)
        return tgt

    def forward_pre(self, tgt, memory, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None,
                    memory_key_padding_mask=None, pos=None, query_pos=None):
        tgt2 = self.norm1(tgt);
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2);
        tgt2 = self.norm2(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt2, query_pos), key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask, key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2);
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None,
                memory_key_padding_mask=None, pos=None, query_pos=None):
        if self.normalize_before: return self.forward_pre(tgt, memory, tgt_mask, memory_mask, tgt_key_padding_mask,
                                                          memory_key_padding_mask, pos, query_pos)
        return self.forward_post(tgt, memory, tgt_mask, memory_mask, tgt_key_padding_mask, memory_key_padding_mask, pos,
                                 query_pos)


def _get_clones(module, N): return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):
    if activation == "relu": return F.relu
    if activation == "gelu": return F.gelu
    if activation == "glu": return F.glu
    if activation == "leaky_relu": return F.leaky_relu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")