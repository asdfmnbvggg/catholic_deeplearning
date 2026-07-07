import torch
import torch.nn as nn

class vanilla_G(nn.Module):
    def __init__(self, z_dim, img_size):
        super().__init__()
        self.img_size = img_size
        self.G = nn.Sequential( #여기에 계속 layer를 쌓거나 활성화 함수 사용
            nn.Linear(in_features=z_dim, out_features=256), #100 -> 256으로 hidden layer 적용
            nn.ReLU(),
            nn.Linear(in_features=256, out_features=512), #256 -> 2512으로 hidden layer 적용
            nn.ReLU(),
            nn.Linear(in_features=512, out_features=1024), #512 -> 1024으로 hidden layer 적용
            nn.ReLU(),
            nn.Linear(in_features=1024, out_features=self.img_size * self.img_size),
            nn.Tanh() #-1에서 1사이의 값으로 조정해주는 활성화 함수
        )
    def forward(self, x): # [batch, z_dim]
        batch_size = x.shape[0] #batch 사이즈 받아 노이즈값 적용
        out = self.G(x) #G(x) 거치면 (B,1,28,28) 이 됨
        out = out.view(batch_size, 1, self.img_size, self.img_size)
        return out

class vanilla_D(nn.Module):
    def __init__(self, img_size):
        super().__init__()
        self.img_size = img_size
        self.D = nn.Sequential(
            nn.Linear(in_features=self.img_size * self.img_size, out_features=1024), #256차원의 hidden으로 쌓아줌
            nn.LeakyReLU(negative_slope=0.2), #LeakyReLU은 ReLU와 다르게 음수에도 살짝 기울기를 줌
            nn.Linear(in_features=1024, out_features=512),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=512, out_features=256),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=256, out_features=128),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(in_features=128, out_features=1),
            nn.Sigmoid(), #0에서 1 사이의 확률값을 출력(이진분류)
        )

    def forward(self, x): # [batch, 1, img_size, img_size]
        batch_size = x.shape[0]
        out = x.view(batch_size, -1) #-1은 알아서 크기 맞추는 것 의미 ->784로 맞춤
        out = self.D(out) # [batch, 1]
        return out #확률값 출력. real이든 fake이든 상관없이

class G_Loss(nn.Module):
    def __init__(self, device):
        super(G_Loss, self).__init__()
        self.device = device
        self.criterion = nn.BCELoss() #nn.BCELoss()를 기준으로 loss 구함

    def forward(self, fake):
        ones = torch.ones_like(fake).to(self.device)  # Discriminator가 생성된 이미지를 실제 이미지로 판별하도록 1로 채워진 레이블 생성
        #ones_like : fake input과 똑같이 batch만큼 1을 채워넣는 함수. 1이랑 실제 확률값이랑 비교해서 loss 값을 구해줌
        g_loss = self.criterion(fake, ones)  # 생성된 이미지가 실제 이미지로 판별되도록 Binary Cross-Entropy Loss 계산
        return g_loss


class D_Loss(nn.Module):
    def __init__(self, device):
        super(D_Loss, self).__init__()
        self.device = device
        self.criterion = nn.BCELoss() #동일하게 nn.BCELoss() 사용

    def forward(self, D_real, D_fake): #D_fake : 가짜이미지 들어왓을때 D가 출력한 확률값 / D_real : 진짜이미지 들어왓을때 D가 출력한 확률값
        #D_real은 1에 가깝게, D_fake는 0에 가깝게 출력해야함
        ones = torch.ones_like(D_real).to(self.device)  # Discriminator가 실제 이미지를 실제 이미지로 판별하도록 1로 채워진 레이블 생성
        zeros = torch.zeros_like(D_fake).to(self.device)  # Discriminator가 생성된 이미지를 가짜 이미지로 판별하도록 0으로 채워진 레이블 생성

        d_real_loss = self.criterion(D_real, ones)  # 실제 이미지가 실제 이미지로 판별되도록 Binary Cross-Entropy Loss 계산
        d_fake_loss = self.criterion(D_fake, zeros)  # 생성된 이미지가 가짜 이미지로 판별되도록 Binary Cross-Entropy Loss 계산
        d_loss = d_real_loss + d_fake_loss  # 두 Loss를 합하여 Discriminator 전체 Loss 계산

        return d_loss, d_real_loss, d_fake_loss
