import torch.nn as nn

#REDES CONVOLUTIVAS PROPIAS
class FlexibleCNN(nn.Module):
    def __init__(self, num_classes, dropout_prob=0.5, hidden_units=256, extra_conv=False):
        super().__init__()
        self.extra_conv = extra_conv
        
        self.features_base = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1), #canales de entrada 3 (RGB), salida 32(canales que miran las diferencias en la imagen)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        
        if extra_conv:
            self.features_extra = nn.Sequential(
                nn.Conv2d(256, 512, kernel_size=3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1,1))
            )
            final_channels = 512
        else:
            self.features_extra = nn.AdaptiveAvgPool2d((1,1))
            final_channels = 256

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Flatten(),
            nn.Linear(final_channels, hidden_units),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_prob * 0.8), # Un poco menos de dropout en la segunda capa
            nn.Linear(hidden_units, num_classes)
        )

    def forward(self, x):
        x = self.features_base(x)
        x = self.features_extra(x)             
        x = self.classifier(x)
        return x