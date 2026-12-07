import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

## Based on FSQ-VAE paper from
# F. Mentzer, D. Minnen, E. Agustsson and M. Tschannen
# "Finite Scalar Quantization: VQ-VAE Made Simple"
# https://doi.org/10.48550/arXiv.2309.15505
# Accessed on 11.03.2024
## Code from GitHub repository: https://github.com/duchenzhuang/FSQ-pytorch

# helper functions

def exists(v):
    return v is not None

def default(*args):
    for arg in args:
        if exists(arg):
            return arg
    return None

"""def pack_one(t, pattern):
    return pack([t], pattern)

def unpack_one(t, ps, pattern):
    return unpack(t, ps, pattern)[0]"""

# tensor helpers

def round_ste(z: torch.Tensor) -> torch.Tensor:
    """Round with straight through gradients."""
    zhat = z.round()
    return z + (zhat - z).detach()

# main class
class FiniteScalerQuantizer(torch.nn.Module):
    def __init__(
            self,
            levels: list[int],
            dim= None, #: optional[int]
            num_codebooks=1,
            keep_num_codebooks_dim= None, #: optional[bool]
            scale = None #: optional[float]

    ):
        super().__init__()
        _levels = torch.tensor(levels, dtype=torch.int32)
        self.register_buffer("_levels", _levels, persistent=False)

        _basis = torch.cumprod(torch.tensor([1] + levels[:-1]), dim=0, dtype=torch.int32)
        self.register_buffer("_basis", _basis, persistent=False)

        self.scale = scale

        codebook_dim = len(levels)
        self.codebook_dim = codebook_dim

        effective_codebook_dim = codebook_dim * num_codebooks
        self.num_codebooks = num_codebooks
        self.effective_codebook_dim = effective_codebook_dim

        keep_num_codebooks_dim = default(keep_num_codebooks_dim, num_codebooks > 1)
        assert not (num_codebooks > 1 and not keep_num_codebooks_dim)
        self.keep_num_codebooks_dim = keep_num_codebooks_dim

        self.dim = default(dim, len(_levels) * num_codebooks)

        has_projections = self.dim != effective_codebook_dim
        self.project_in = nn.Linear(self.dim, effective_codebook_dim) if has_projections else nn.Identity()
        self.project_out = nn.Linear(effective_codebook_dim, self.dim) if has_projections else nn.Identity()
        self.has_projections = has_projections

        self.codebook_size = self._levels.prod().item()

        implicit_codebook = self.indices_to_codes(torch.arange(self.codebook_size), project_out=False)
        self.register_buffer("implicit_codebook", implicit_codebook, persistent=False)

    def bound(self, z: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        """Bound `z`, an array of shape (..., d)."""
        half_l = (self._levels - 1) * (1 - eps) / 2
        offset = torch.where(self._levels % 2 == 0, 0.5, 0.0)
        shift = (offset / half_l).tan()
        return (z + shift).tanh() * half_l - offset

    def quantize(self, z: torch.Tensor) -> torch.Tensor:
        """Quantizes z, returns quantized zhat, same shape as z."""
        quantized = round_ste(self.bound(z))
        half_width = self._levels // 2  # Renormalize to [-1, 1].
        return quantized / half_width

    def _scale_and_shift(self, zhat_normalized: torch.Tensor) -> torch.Tensor:
        half_width = self._levels // 2
        return (zhat_normalized * half_width) + half_width

    def _scale_and_shift_inverse(self, zhat: torch.Tensor) -> torch.Tensor:
        half_width = self._levels // 2
        return (zhat - half_width) / half_width

    def codes_to_indices(self, zhat: torch.Tensor) -> torch.Tensor:
        """Converts a `code` to an index in the codebook."""
        assert zhat.shape[-1] == self.codebook_dim
        zhat = self._scale_and_shift(zhat)
        return (zhat * self._basis).sum(dim=-1).to(torch.int32)

    def indices_to_codes(
            self,
            indices: torch.Tensor,
            project_out=True
    ) -> torch.Tensor:
        """Inverse of `codes_to_indices`."""

        is_img_or_video = indices.ndim >= (3 + int(self.keep_num_codebooks_dim))

        # einops
        #indices = rearrange(indices, '... -> ... 1')
        indices = indices.unsqueeze(-1)
        codes_non_centered = (indices // self._basis) % self._levels
        codes = self._scale_and_shift_inverse(codes_non_centered)

        if self.keep_num_codebooks_dim:
            #einops
            #codes = rearrange(codes, '... c d -> ... (c d)')
            codes = codes.reshape(codes.size(0), codes.size(1),-1)
            codes = codes.reshape(*codes.shape[:-2],-1)

        if project_out:
            codes = self.project_out(codes)

        if is_img_or_video:
            #einops
            #codes = rearrange(codes, 'b ... d -> b d ...')
            codes=codes.permute(0, -1, *range(1, codes.dim() - 1))

        return codes

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        einstein notation
        b - batch
        n - sequence (or flattened spatial dimensions)
        d - feature dimension, which is also log2(codebook size)
        c - number of codebook dim
        """

        #is_img_or_video = z.ndim >= 4

        # standardize image or video into (batch, seq, dimension)

        #if is_img_or_video:
        #    z = rearrange(z, 'b d ... -> b ... d')
        #    z, ps = pack_one(z, 'b * d')

        assert z.shape[-1] == self.dim, f'expected dimension of {self.dim} but found dimension of {z.shape[-1]}'

        z = self.project_in(z)

        # einops
        #z = rearrange(z, 'b n (c d) -> b n c d', c=self.num_codebooks)
        c = self.num_codebooks
        d = int(z.size(2)/c)
        z = z.view(-1, z.size(1), c, d)

        codes = self.quantize(z)
        indices = self.codes_to_indices(codes)

        # einops
        #codes = rearrange(codes, 'b n c d -> b n (c d)')
        codes = codes.view(codes.size(0), codes.size(1), -1)

        out = self.project_out(codes) # z_q

        # reconstitute image or video dimensions

        #if is_img_or_video:
        #    out = unpack_one(out, ps, 'b * d')
        #    out = rearrange(out, 'b ... d -> b d ...')

        #    indices = unpack_one(indices, ps, 'b * c')

        #if not self.keep_num_codebooks_dim:
        #    indices = rearrange(indices, '... 1 -> ...')

        return out

## CODE FROM:
# https://github.com/MishaLaskin/vqvae/tree/master
class ResidualLayer(nn.Module):
    """
    One residual layer inputs:
    - in_dim : the input dimension
    - h_dim : the hidden layer dimension
    - res_h_dim : the hidden dimension of the residual block
    """

    def __init__(self, in_dim, h_dim, res_h_dim):
        super(ResidualLayer, self).__init__()
        self.res_block = nn.Sequential(
            nn.ReLU(True),
            nn.Conv1d(in_dim, res_h_dim,kernel_size=3,
                      stride=1, padding=1, bias=False),
            nn.ReLU(True),
            nn.Conv1d(res_h_dim, h_dim,kernel_size=3,
                      stride=1, padding=1, bias=False)
        )

    def forward(self, x):
        x = x + self.res_block(x)
        return x

## CODE FROM:
# https://github.com/MishaLaskin/vqvae/tree/master

class ResidualStack(nn.Module):
    """
    A stack of residual layers inputs:
    - in_dim : the input dimension
    - h_dim : the hidden layer dimension
    - res_h_dim : the hidden dimension of the residual block
    - n_res_layers : number of layers to stack
    """

    def __init__(self, in_dim, h_dim, res_h_dim, n_res_layers):
        super(ResidualStack, self).__init__()
        self.n_res_layers = n_res_layers
        # 03.06.2026 - Adaptation by Karin Yu
        self.stack = nn.ModuleList(
            [ResidualLayer(in_dim, h_dim, res_h_dim) for _ in range(n_res_layers)])

    def forward(self, x):
        for layer in self.stack:
            x = layer(x)
        x = F.relu(x)
        return x