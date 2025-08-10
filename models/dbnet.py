# models/dbnet.py
import torch
import torch.nn as nn
import torchvision.models as models

class DBNet(nn.Module):
    def __init__(self, backbone='resnet18', pretrained=True):
        super(DBNet, self).__init__()
        resnet = models.resnet18(pretrained=pretrained)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])  # Remove avgpool & fc

        self.conv = nn.Sequential(
            nn.Conv2d(512, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 1, kernel_size=1)  # Binary segmentation map
        )

    def forward(self, x):
        features = self.backbone(x)       # [B, 512, H/32, W/32]
        prob_map = torch.sigmoid(self.conv(features))  # [B, 1, H/32, W/32]
        return {"prob_map": prob_map}


if __name__ == "__main__":
    model = DBNet()
    x = torch.randn(1, 3, 512, 512)
    y = model(x)
    print("DBNet Output Shape:", y["prob_map"].shape)
