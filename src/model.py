"""웨이퍼 맵 불량 분류용 작은 CNN."""
import torch.nn as nn


class WaferCNN(nn.Module):
    """입력: (N,1,64,64) 값[0,1] / 출력: 8개 클래스 점수."""

    def __init__(self, num_classes=8):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 크기 절반
            )

        self.features = nn.Sequential(
            block(1, 32),    # 64 -> 32
            block(32, 64),   # 32 -> 16
            block(64, 128),  # 16 -> 8
            nn.AdaptiveAvgPool2d(1),  # 8x8 -> 1x1 (위치 무관 요약)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
