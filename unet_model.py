import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF

class UNET(nn.Module):
    def __init__(self,
                 in_channels=3, 
                 out_channels=1, 
                 features=[64, 128, 256, 512, 1024]):
        super(UNET, self).__init__()

        self.down_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()

        # Down
        for feature in features:
            self.down_blocks.append(nn.Sequential(
                nn.Conv2d(in_channels, feature, 3, 1, 1, bias=False),
                nn.BatchNorm2d(feature),
                nn.ReLU(inplace=True),
                nn.Conv2d(feature, feature, 3, 1, 1, bias=False),
                nn.BatchNorm2d(feature),
                nn.ReLU(inplace=True)
            ))
            in_channels = feature

        # Up
        for feature in reversed(features[:-1]):
            self.up_blocks.append(nn.ConvTranspose2d(in_channels, feature, 2, 2))
            self.up_blocks.append(nn.Sequential(
                nn.Conv2d(in_channels, feature, 3, 1, 1, bias=False),
                nn.BatchNorm2d(feature),
                nn.ReLU(inplace=True),
                nn.Conv2d(feature, feature, 3, 1, 1, bias=False),
                nn.BatchNorm2d(feature),
                nn.ReLU(inplace=True)
            ))
            in_channels = feature

        self.final_conv = nn.Conv2d(features[0], out_channels, 1)

    def forward(self, x):
        skip_connections = []

        for block in self.down_blocks[:-1]:
            x = block(x)
            skip_connections.append(x)
            x = F.max_pool2d(x, 2, 2)

        x = self.down_blocks[-1](x)

        for i in range(0, len(self.up_blocks), 2):
            x = self.up_blocks[i](x)
            skip = skip_connections.pop()

            if x.shape[2:] != skip.shape[2:]:
                x = TF.resize(x, size=skip.shape[2:])

            x = torch.cat((skip, x), dim=1)
            x = self.up_blocks[i+1](x)

        return self.final_conv(x)