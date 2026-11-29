import torch
import torch.nn as nn
import torchvision.models as models


class DegradationClassifier(nn.Module):
    """오염 타입 분류기 (ResNet-18, 5개 타입)"""

    def __init__(self, num_types=5):
        super().__init__()
        # ResNet18 백본
        self.backbone = models.resnet18(pretrained=False)

        # 마지막 레이어 교체
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_types)

    def forward(self, x):
        return self.backbone(x)


if __name__ == '__main__':
    model = DegradationClassifier(num_types=5)
    x = torch.randn(1, 3, 256, 256)
    out = model(x)
    print(f'분류기 출력: {out.shape}')
    print(f'예측 타입: {out.argmax(dim=1)}')
