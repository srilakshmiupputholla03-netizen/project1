import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

#  Generator (UNet)
class UNetGenerator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, features=64):
        super().__init__()

        self.enc1 = self._block(in_channels, features, bn=False)
        self.enc2 = self._block(features, features*2)
        self.enc3 = self._block(features*2, features*4)
        self.enc4 = self._block(features*4, features*8)

        self.dec1 = self._upblock(features*8, features*4)
        self.dec2 = self._upblock(features*8, features*2)
        self.dec3 = self._upblock(features*4, features)

        self.final = nn.Sequential(
            nn.ConvTranspose2d(features*2, out_channels, 4, 2, 1),
            nn.Tanh()
        )

    def _block(self, in_c, out_c, bn=True):
        layers = [
            nn.Conv2d(in_c, out_c, 4, 2, 1, bias=False)
        ]
        if bn:
            layers.append(nn.BatchNorm2d(out_c))
        layers.append(nn.LeakyReLU(0.2))
        return nn.Sequential(*layers)

    def _upblock(self, in_c, out_c):
        return nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, 4, 2, 1),
            nn.BatchNorm2d(out_c),
            nn.ReLU()
        )

    def forward(self, x):

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        d1 = self.dec1(e4)
        d1 = torch.cat([d1,e3],1)

        d2 = self.dec2(d1)
        d2 = torch.cat([d2,e2],1)

        d3 = self.dec3(d2)
        d3 = torch.cat([d3,e1],1)

        return self.final(d3)

#  PatchGAN Discriminator
class PatchGANDiscriminator(nn.Module):

    def __init__(self,in_channels=3,features=64):
        super().__init__()

        self.model = nn.Sequential(

            nn.Conv2d(in_channels,features,4,2,1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(features,features*2,4,2,1),
            nn.BatchNorm2d(features*2),
            nn.LeakyReLU(0.2),

            nn.Conv2d(features*2,features*4,4,2,1),
            nn.BatchNorm2d(features*4),
            nn.LeakyReLU(0.2),

            nn.Conv2d(features*4,features*8,4,1,1),
            nn.BatchNorm2d(features*8),
            nn.LeakyReLU(0.2),

            nn.Conv2d(features*8,1,4,1,1)
        )

    def forward(self,x):
        return self.model(x)

#  VGG Perceptual Loss
class VGGPerceptualLoss(nn.Module):

    def __init__(self):
        super().__init__()

        vgg=models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        self.feature_extractor=nn.Sequential(*list(vgg.features.children())[:16]).eval()

        for p in self.feature_extractor.parameters():
            p.requires_grad=False

    def forward(self,img1,img2):

        mean=torch.tensor([0.485,0.456,0.406]).view(1,3,1,1).to(img1.device)
        std=torch.tensor([0.229,0.224,0.225]).view(1,3,1,1).to(img1.device)

        img1=((img1+1)/2-mean)/std
        img2=((img2+1)/2-mean)/std

        f1=self.feature_extractor(img1)
        f2=self.feature_extractor(img2)

        return F.l1_loss(f1,f2)

def load_user_image(image_path,device):

    img=cv2.imread(image_path)

    if img is None:
        raise ValueError("Image not found. Check path.")

    img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

    img=cv2.resize(img,(256,256))

    img=img.astype(np.float32)/255.0

    img=torch.tensor(img).permute(2,0,1).unsqueeze(0)

    img=img*2-1

    img=img.to(device)

    return img

#  Creating a Low Light Input
def create_low_light(real_B):

    img01=(real_B+1)/2

    dark=torch.pow(img01,3.0)

    noise=torch.randn_like(dark)*0.05

    dark=torch.clamp(dark+noise,0,1)

    real_A=dark*2-1

    return real_A

#  Visualization
def save_output(real_A,fake_B,real_B):

    #  Denormalize images from [-1,1] to [0,1]
    real_A=(real_A+1)/2
    fake_B=(fake_B+1)/2
    real_B=(real_B+1)/2

    #  Convert to numpy arrays and remove batch dimension
    real_A=real_A.squeeze().permute(1,2,0).cpu().numpy()
    fake_B=fake_B.squeeze().permute(1,2,0).cpu().numpy()
    real_B=real_B.squeeze().permute(1,2,0).cpu().numpy()

    #  Concatenate images horizontally
    output_image=np.hstack([real_A,fake_B,real_B])

    #  Display image using matplotlib
    plt.figure(figsize=(15,5))
    plt.imshow(output_image)
    plt.title('Low Light Input | Generated Output | Original Image')
    plt.axis('off')
    plt.show()
