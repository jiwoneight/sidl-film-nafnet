# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# NAFNet with FiLM conditioning for degradation type
# 이 파일은 공식 NAFNet 저장소의 basicsr/models/archs/ 안에 넣어서 사용한다.
# ------------------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.models.archs.arch_util import LayerNorm2d
from basicsr.models.archs.local_arch import Local_Base


class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class FiLM(nn.Module):
    """Feature-wise Linear Modulation"""
    def __init__(self, condition_dim, feature_dim):
        super().__init__()
        self.scale = nn.Linear(condition_dim, feature_dim)
        self.shift = nn.Linear(condition_dim, feature_dim)

        # 초기값: scale=1, shift=0 (아무 영향 없는 상태)
        nn.init.zeros_(self.scale.weight)
        nn.init.ones_(self.scale.bias)
        nn.init.zeros_(self.shift.weight)
        nn.init.zeros_(self.shift.bias)

    def forward(self, x, condition):
        # condition: (B, condition_dim)
        # x: (B, C, H, W)
        scale = self.scale(condition).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        shift = self.shift(condition).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        return x * scale + shift


class NAFBlockFiLM(nn.Module):
    def __init__(self, c, DW_Expand=2, FFN_Expand=2, drop_out_rate=0., condition_dim=None):
        super().__init__()
        dw_channel = c * DW_Expand
        self.conv1 = nn.Conv2d(in_channels=c, out_channels=dw_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(in_channels=dw_channel, out_channels=dw_channel, kernel_size=3, padding=1, stride=1, groups=dw_channel, bias=True)
        self.conv3 = nn.Conv2d(in_channels=dw_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=dw_channel // 2, out_channels=dw_channel // 2, kernel_size=1, padding=0, stride=1, groups=1, bias=True),
        )

        self.sg = SimpleGate()

        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(in_channels=c, out_channels=ffn_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(in_channels=ffn_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

        # FiLM 모듈
        self.use_film = condition_dim is not None
        if self.use_film:
            self.film = FiLM(condition_dim, c)

    def forward(self, inp, condition=None):
        x = inp
        x = self.norm1(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        x = self.dropout1(x)

        # FiLM 조건 주입
        if self.use_film and condition is not None:
            x = self.film(x, condition)

        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)
        x = self.dropout2(x)

        return y + x * self.gamma


class NAFNetFiLM(nn.Module):
    def __init__(self, img_channel=3, width=16, middle_blk_num=1,
                 enc_blk_nums=[], dec_blk_nums=[],
                 num_types=5, condition_dim=64):
        super().__init__()

        # 타입 임베딩
        self.type_embedding = nn.Embedding(num_types, condition_dim)

        self.intro = nn.Conv2d(in_channels=img_channel, out_channels=width, kernel_size=3, padding=1, stride=1, groups=1, bias=True)
        self.ending = nn.Conv2d(in_channels=width, out_channels=img_channel, kernel_size=3, padding=1, stride=1, groups=1, bias=True)

        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.middle_blks = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()

        chan = width
        for num in enc_blk_nums:
            self.encoders.append(
                nn.ModuleList([NAFBlockFiLM(chan, condition_dim=condition_dim) for _ in range(num)])
            )
            self.downs.append(nn.Conv2d(chan, 2*chan, 2, 2))
            chan = chan * 2

        self.middle_blks = nn.ModuleList(
            [NAFBlockFiLM(chan, condition_dim=condition_dim) for _ in range(middle_blk_num)]
        )

        for num in dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, 1, bias=False),
                    nn.PixelShuffle(2)
                )
            )
            chan = chan // 2
            self.decoders.append(
                nn.ModuleList([NAFBlockFiLM(chan, condition_dim=condition_dim) for _ in range(num)])
            )

        self.padder_size = 2 ** len(self.encoders)

    def forward(self, inp, type_label=None):
        B, C, H, W = inp.shape
        inp = self.check_image_size(inp)

        # 조건 임베딩
        condition = None
        if type_label is not None:
            condition = self.type_embedding(type_label.squeeze(1))  # (B, condition_dim)

        x = self.intro(inp)

        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            for block in encoder:
                x = block(x, condition)
            encs.append(x)
            x = down(x)

        for block in self.middle_blks:
            x = block(x, condition)

        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up(x)
            x = x + enc_skip
            for block in decoder:
                x = block(x, condition)

        x = self.ending(x)
        x = x + inp

        return x[:, :, :H, :W]

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h))
        return x


if __name__ == '__main__':
    # 테스트
    model = NAFNetFiLM(
        img_channel=3,
        width=16,
        middle_blk_num=1,
        enc_blk_nums=[1, 1, 1, 8],
        dec_blk_nums=[1, 1, 1, 1],
        num_types=5,
        condition_dim=64
    )

    x = torch.randn(2, 3, 256, 256)
    type_label = torch.LongTensor([[0], [1]])

    out = model(x, type_label)
    print(f'출력 크기: {out.shape}')
    print('NAFNetFiLM 테스트 성공')
