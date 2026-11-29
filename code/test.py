import os
import sys
import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# 공식 NAFNet 저장소 위치 (basicsr 모듈을 불러오기 위해 필요)
NAFNET_ROOT = os.environ.get('NAFNET_ROOT', '../NAFNet')
sys.path.append(NAFNET_ROOT)

from basicsr.models.archs.NAFNet_film_arch import NAFNetFiLM
from basicsr.models.archs.NAFNet_arch import NAFNet
from dataset import SIDLDataset
from classifier import DegradationClassifier


def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 모델 로드
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    condition = checkpoint['condition']

    if condition == 'none':
        model = NAFNet(
            img_channel=3, width=16, middle_blk_num=1,
            enc_blk_nums=[1, 1, 1, 8], dec_blk_nums=[1, 1, 1, 1]
        ).to(device)
    else:
        model = NAFNetFiLM(
            img_channel=3, width=16, middle_blk_num=1,
            enc_blk_nums=[1, 1, 1, 8], dec_blk_nums=[1, 1, 1, 1],
            num_types=5, condition_dim=64
        ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 주의: train.py가 분류기 가중치를 저장하지 않기 때문에
    # 여기서 만드는 분류기는 학습되지 않은 상태다. (README의 '알려진 한계' 참고)
    classifier = None
    if condition == 'pred':
        classifier = DegradationClassifier(num_types=5).to(device)

    type_names = {0: 'Dust', 1: 'Fingerprint', 2: 'Scratch', 3: 'Water', 4: 'Mixed'}

    results = {}
    for t in range(5):
        results[t] = {0: [], 1: [], 2: []}

    val_dataset = SIDLDataset(args.data_root, split='val')
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=4)

    with torch.no_grad():
        for input_img, target_img, type_label, diff_label in val_loader:
            input_img = input_img.to(device)
            target_img = target_img.to(device)
            type_label = type_label.to(device)

            if condition == 'none':
                output = model(input_img)
            elif condition == 'gt':
                output = model(input_img, type_label)
            elif condition == 'pred':
                pred_type = classifier(input_img).argmax(dim=1, keepdim=True)
                output = model(input_img, pred_type)

            out_np = output.cpu().numpy()[0].transpose(1, 2, 0)
            tgt_np = target_img.cpu().numpy()[0].transpose(1, 2, 0)
            out_np = np.clip(out_np, 0, 1)

            p = psnr(tgt_np, out_np, data_range=1.0)
            s = ssim(tgt_np, out_np, data_range=1.0, channel_axis=2)

            t_idx = type_label.item()
            d_idx = diff_label.item()

            if d_idx >= 0:
                results[t_idx][d_idx].append((p, s))

    print(f'\n=== 결과: {condition} 모델 ===\n')
    print(f'{"타입":<12} {"Easy PSNR":<12} {"Med PSNR":<12} {"Hard PSNR":<12} {"Avg PSNR":<12} {"Avg SSIM":<12}')
    print('-' * 72)

    for t_idx, t_name in type_names.items():
        row_psnr = []
        for d_idx in range(3):
            vals = results[t_idx][d_idx]
            if vals:
                row_psnr.append(f'{np.mean([v[0] for v in vals]):.2f}')
            else:
                row_psnr.append('N/A')

        all_psnr = [v[0] for d in range(3) for v in results[t_idx][d]]
        all_ssim = [v[1] for d in range(3) for v in results[t_idx][d]]
        avg_p = np.mean(all_psnr) if all_psnr else 0
        avg_s = np.mean(all_ssim) if all_ssim else 0
        print(f'{t_name:<12} {row_psnr[0]:<12} {row_psnr[1]:<12} {row_psnr[2]:<12} {avg_p:<12.2f} {avg_s:<12.4f}')

    print()
    all_psnr = [v[0] for t in range(5) for d in range(3) for v in results[t][d]]
    all_ssim = [v[1] for t in range(5) for d in range(3) for v in results[t][d]]
    print(f'전체 평균 PSNR: {np.mean(all_psnr):.2f}')
    print(f'전체 평균 SSIM: {np.mean(all_ssim):.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='../data')
    parser.add_argument('--model_path', type=str, required=True)
    args = parser.parse_args()
    evaluate(args)
