import torch
import torch.nn as nn

# Networks G & D
class conditional_G(nn.Module):
    def __init__(self, z_dim, img_size):
        super().__init__()
        self.img_size = img_size # 생성할 이미지의 한 변의 크기
        # G 네트워크 정의
        self.G = nn.Sequential(
            nn.Linear(in_features=z_dim * 2, out_features=256),  # input size is z_dim + condition size
            nn.ReLU(), #RELU 활성화 함수 사용
            # 입력 features 수는 256, 출력 features 수는 512
            nn.Linear(in_features=256, out_features=512),
            nn.ReLU(), #RELU 활성화 함수 사용
            # 입력 features 수는 512, 출력 features 수는 1024
            nn.Linear(in_features=512, out_features=1024),
            nn.ReLU(), #RELU 활성화 함수 사용
            nn.Linear(in_features=1024, out_features=self.img_size * self.img_size), # 최종 출력 크기는 이미지 크기와 동일
            nn.Tanh() # 출력 데이터를 -1과 1 사이로 조정
        )

    def forward(self, x, c):
        batch_size = x.shape[0] # 입력 x의 배치 크기
        c = c.unsqueeze(1).expand(x.size())  # condition을 배치 사이즈 만큼 확장하여 x와 크기를 맞춰준다.
        x = torch.cat((x, c), dim=1)  # noise와 condition을 합쳐서 G의 입력으로 사용한다.
        out = self.G(x) # 생성자 네트워크 사용
        out = out.view(batch_size, 1, self.img_size, self.img_size) # 출력을 이미지 형태로 재구성
        return out


class conditional_D(nn.Module):
    def __init__(self, img_size):
        super().__init__()
        self.img_size = img_size # 입력 이미지의 한 변의 크기
        #D 네트워크 정의
        self.D = nn.Sequential(
            #입력 features 수는 (이미지 크기 * 이미지 크기 * 2), 출력 features 수는 1024
            nn.Linear(in_features=self.img_size * self.img_size * 2, out_features=1024),
            nn.LeakyReLU(negative_slope=0.2), #LeakyReLU 활성화 함수 사용
            # 입력 features 수는 1024, 출력 features 수는 512
            nn.Linear(in_features=1024, out_features=512),
            nn.LeakyReLU(negative_slope=0.2), #LeakyReLU 활성화 함수 사용
            # 입력 features 수는 512, 출력 features 수는 256
            nn.Linear(in_features=512, out_features=256),
            nn.LeakyReLU(negative_slope=0.2), #LeakyReLU 활성화 함수 사용
            # 입력 features 수는 256, 출력 features 수는 128
            nn.Linear(in_features=256, out_features=128),
            nn.LeakyReLU(negative_slope=0.2), #LeakyReLU 활성화 함수 사용
            # 입력 features 수는 128, 출력 features 수는 1
            nn.Linear(in_features=128, out_features=1),
            nn.Sigmoid(), # Sigmoid 활성화 함수 사용 / 0에서 1 사이의 확률값을 출력
        )

    def forward(self, x, c):
        batch_size = x.shape[0] # 입력 x의 배치 크기
        out = x.view(batch_size, -1) #-1은 알아서 크기 맞추는 것 의미
        c = c.unsqueeze(1).expand(out.size())
        out = torch.cat((out, c), dim=1)
        out = self.D(out)  # [batch, 1]
        return out