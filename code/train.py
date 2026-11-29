import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
import numpy as np

# 공식 NAFNet 저장소 위치 (basicsr 모듈을 불러오기 위해 필요)
NAFNET_ROOT = os.environ.get('NAFNET_ROOT', '../NAFNet')
sys.path.append(NAFNET_ROOT)

from basicsr.models.archs.NAFNet_film_arch import NAFNetFiLM
from basicsr.models.archs.NAFNet_arch import NAFNet
from dataset import SIDLDataset
from classifier import DegradationClassifier


def train(args):
    train_dataset = SIDLDataset(args.data_root, split='train')
    val_dataset = SIDLDataset(args.data_root, split='val')

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=1,
                            shuffle=False, num_workers=4)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'사용 장치: {device}')

    # 모델 선택
    if args.condition == 'none':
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

    # 분류기 (pred 모드일 때)
    classifier = None
    if args.condition == 'pred':
        classifier = DegradationClassifier(num_types=5).to(device)
        cls_optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-4)
        cls_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3, betas=(0.9, 0.9))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-7)
    criterion = nn.L1Loss()

    best_psnr = 0
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        if classifier:
            classifier.train()

        total_loss = 0
        for input_img, target_img, type_label, diff_label in tqdm(train_loader,
                                                                    desc=f'Epoch {epoch+1}/{args.epochs}'):
            input_img = input_img.to(device)
            target_img = target_img.to(device)
            type_label = type_label.to(device)

            # 조건 설정
            if args.condition == 'none':
                output = model(input_img)
            elif args.condition == 'gt':
                output = model(input_img, type_label)
            elif args.condition == 'pred':
                with torch.no_grad():
                    pred_type = classifier(input_img).argmax(dim=1, keepdim=True)
                output = model(input_img, pred_type)

            loss = criterion(output, target_img)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 분류기 학습
            if classifier:
                cls_optimizer.zero_grad()
                cls_out = classifier(input_img)
                cls_loss = cls_criterion(cls_out, type_label.squeeze(1))
                cls_loss.backward()
                cls_optimizer.step()

            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        val_psnr = validate(model, classifier, val_loader, device, args.condition)
        print(f'Epoch {epoch+1}: Loss={avg_loss:.4f}, Val PSNR={val_psnr:.2f}')

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'psnr': best_psnr,
                'condition': args.condition
            }, os.path.join(args.save_dir, 'best_model.pth'))
            print(f'모델 저장 (Best PSNR: {best_psnr:.2f})')


def validate(model, classifier, val_loader, device, condition_type):
    model.eval()
    total_psnr = 0

    with torch.no_grad():
        for input_img, target_img, type_label, diff_label in val_loader:
            input_img = input_img.to(device)
            target_img = target_img.to(device)
            type_label = type_label.to(device)

            if condition_type == 'none':
                output = model(input_img)
            elif condition_type == 'gt':
                output = model(input_img, type_label)
            elif condition_type == 'pred':
                pred_type = classifier(input_img).argmax(dim=1, keepdim=True)
                output = model(input_img, pred_type)

            out_np = output.cpu().numpy()[0].transpose(1, 2, 0)
            tgt_np = target_img.cpu().numpy()[0].transpose(1, 2, 0)
            out_np = np.clip(out_np, 0, 1)
            total_psnr += psnr(tgt_np, out_np, data_range=1.0)

    return total_psnr / len(val_loader)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='../data')
    parser.add_argument('--condition', type=str, default='none',
                        choices=['none', 'gt', 'pred'])
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--save_dir', type=str, default='./checkpoints')
    args = parser.parse_args()

    train(args)
