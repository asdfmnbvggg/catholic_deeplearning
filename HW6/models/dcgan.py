import torch.nn as nn

# Networks G & D
class dcgan_G(nn.Module):
    def __init__(self, z_dim, img_size):
        super().__init__()
        self.img_size = img_size
        # 생성자의 신경망 구성
        self.G = nn.Sequential(
            # 역합성곱 층: z_dim 채널에서 시작해 64개의 7x7 특징 맵 생성
            nn.ConvTranspose2d(in_channels=z_dim, out_channels=64, kernel_size=7,
                               stride=1, padding=0, bias=False), # [64, 7, 7]
            nn.BatchNorm2d(64),
            nn.ReLU(), #ReLU 활성화 함수 사용

            nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=4,
                               stride=2, padding=1, bias=False), # [32, 14, 14]
            nn.BatchNorm2d(32),
            nn.ReLU(), #ReLU 활성화 함수 사용

            nn.ConvTranspose2d(in_channels=32, out_channels=1, kernel_size=4,
                               stride=2, padding=1, bias=False), # [1, 28, 28]
            nn.Tanh() #Tanh 활성화 함수 사용
        )

        for m in self.modules() : #모델의 모듈 반복
            if isinstance(m, nn.ConvTranspose2d):
                # ConvTranspose2d 레이어의 가중치를 평균이 0.0이고 표준편차가 0.02인 정규분포로 초기화
                nn.init.normal_(m.weight.data, mean=0.0, std=0.02)
            elif isinstance(m, nn.BatchNorm2d):
                # BatchNorm2d 레이어의 가중치를 평균이 1.0이고 표준편차가 0.02인 정규분포로 초기화
                nn.init.normal_(m.weight.data, 1.0, 0.02)
                # BatchNorm2d 레이어의 bias를 0으로 초기화
                nn.init.constant_(m.bias.data, 0)

    def forward(self, x):
        batch_size = x.shape[0] #배치 사이즈 가져옴
        x = x.view(batch_size, -1, 1, 1) #-1은 자동으로 차원을 계산하여 평탄화해주는 역할
        out = self.G(x)
        return out

class dcgan_D(nn.Module):
    def __init__(self, img_size):
        super().__init__()
        self.img_size = img_size #이미지크기 변수로 저장
        self.D = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=4,
                      stride=2, padding=1, bias=False), # [32, 14, 14] / 1채널을 32채널로 반환
            nn.BatchNorm2d(num_features=32),
            nn.LeakyReLU(negative_slope=0.2), #LeakyReLU 활성화 함수 사용

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4,
                      stride=2, padding=1, bias=False), # [64, 7, 7] /32채널을 64채널로 반환
            nn.BatchNorm2d(num_features=64),
            nn.LeakyReLU(negative_slope=0.2), #LeakyReLU 활성화 함수 사용

            nn.Conv2d(in_channels=64, out_channels=1, kernel_size=7,
                      stride=1, padding=0, bias=False), # [1, 1, 1] / 64채널을 1채널로 반환
            nn.Sigmoid(), #Sigmoid 활성화 함수 사용
        )

        for m in self.modules() : #모듈 반복하며 초기화
            if isinstance(m, nn.Conv2d):
                # Conv2d 레이어의 가중치를 평균이 0.0이고 표준편차가 0.02인 정규분포로 초기화
                nn.init.normal_(m.weight.data, mean=0.0, std=0.02)
            elif isinstance(m, nn.BatchNorm2d):
                # BatchNorm2d 레이어의 가중치를 평균이 1.0이고 표준편차가 0.02인 정규분포로 초기화
                nn.init.normal_(m.weight.data, 1.0, 0.02)
                # BatchNorm2d 레이어의 bias를 0으로 초기화
                nn.init.constant_(m.bias.data, 0)

    def forward(self, x):
        #x의 배치크기를 가져옴
        batch_size = x.shape[0] # [b, 1, 28, 28]
        out = self.D(x) # [batch, 1, 1, 1]
        #출력 차원을 축소 함
        out = out.squeeze()
        return out