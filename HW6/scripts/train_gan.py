import torch
import time
import os
import random
import sys
import yaml

import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision import datasets
from torchvision.utils import save_image
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from Homework6.models.gan import vanilla_D, vanilla_G, G_Loss, D_Loss
from Homework6.models.cgan import conditional_G, conditional_D
from Homework6.models.dcgan import dcgan_D, dcgan_G

def main():

    # 명령줄 인수가 2개 이상인지 확인
    if len(sys.argv) >= 2:
        params_filename = sys.argv[1]
        print(sys.argv)
    else:
        params_filename = '../config/fashion_mnist_gan.yaml'

    # 파라미터 파일을 읽어와서 params 변수에 저장
    with open(params_filename, 'r', encoding="UTF8") as f:
        params = yaml.safe_load(f)

    # 랜덤 시드 세팅
    if 'random_seed' in params:
        seed = params['random_seed']
        random.seed(seed) # Python 랜덤 시드 설정
        torch.manual_seed(seed) # PyTorch 랜덤 시드 설정
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # 사용 가능한 장치 설정 (CUDA가 사용 가능하면 CUDA, 아니면 CPU)
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(device) # 선택된 장치를 출력
    torch.backends.cudnn.benchmark = True

    # 데이터 로드

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=0.5, std=0.5)])
    if params['task'] == "MNIST":
        # 파이토치에서 제공하는 MNIST dataset
        train_dataset = datasets.MNIST(root='./data', train=True, transform=transforms, download=True)

    elif params['task'] == "Fashion":
        # dataset & loader
        train_dataset = datasets.FashionMNIST(root='./data', train=True, transform=transform, download=True)

    # 배치 단위로 네트워크에 데이터를 넘겨주는 Data loader
    train_loader = DataLoader(dataset=train_dataset,batch_size=params['batch_size'], shuffle=True) #batch를 100으로 자름
    # 학습 모델 생성

    if params['model'] == 'Vanilla':
        G = vanilla_G(params['z_dim'], params['img_size']).to(device)
        D = vanilla_D(params['img_size']).to(device)
    elif params['model'] == 'CGAN':
        G = conditional_G(params['z_dim'], params['img_size']).to(device)
        D = conditional_D(params['img_size']).to(device)
    elif params['model'] == 'DCGAN':
        G = dcgan_G(params['z_dim'], params['img_size']).to(device)
        D = dcgan_D(params['img_size']).to(device)

    # Loss
    G_loss = G_Loss(device) #G loss 생성
    D_loss = D_Loss(device) #D loss 생성

    # optimizer
    G_optim = torch.optim.Adam(G.parameters(), lr=params['lr_G'], betas=(params['beta1'], params['beta2'])) #G optim 생성
    D_optim = torch.optim.Adam(D.parameters(), lr=params['lr_D'], betas=(params['beta1'], params['beta2'])) #D optim 생성

    #현재 시간 표시하는 타임스탬프 생성
    timestamp = str(int(time.time()))
    #출력 디렉토리 설정
    out_dir = os.path.abspath((os.path.join(os.path.curdir, "runs", timestamp))) #실행 결과 저장
    checkpoint_dir = os.path.abspath(os.path.join(out_dir, "checkpoints")) #체크포인트 저장
    images_dir = os.path.abspath(os.path.join(out_dir, "images")) #이미지 저장
    summary_dir = os.path.join(out_dir, "summaries") #요약 파일 저장

    #디렉토리 존재 X시 생성
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if not os.path.exists(images_dir):
        os.makedirs(images_dir)

    writer = SummaryWriter(summary_dir) # TensorBoard를 위한 초기화
     # training 시작
    start_time = time.time()
    global_steps = 0
    print('========================================')
    print("Start training...")
    # 이미지 생성에 사용할 고정 random number
    if params['model'] == 'Vanilla' or params['model'] == 'DCGAN':
        eval_z = torch.randn(params['num_show_img'], params['z_dim']).to(device)
    elif params['model'] == 'CGAN':
        eval_c = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9],
                              dtype=torch.float32).to(device)  # 만들어야 할 condition을 지정.
        eval_z = torch.randn(eval_c.shape[0], params['z_dim']).to(device) #generation을 잘하고 있는지 확인 가능

    def to_img(x): #시각화 하기위해 픽셀 값으로 바꿔줌
        return torch.clamp((x + 1) / 2, 0, 1)  # 0~1 사이로 강제로만들기

    for epoch in range(params['max_epochs']):
        for images, labels in train_loader:
            G.train()
            D.train()
            images = images.to(device)
            labels = labels.to(device) #lable을 정해줄 때 사용함. CGAN에서만 사용
            ### update D ###
            z = torch.randn(params['batch_size'], params['z_dim']).to(device)

            if params['model'] == 'Vanilla' or params['model'] == 'DCGAN':
                fake_images = G(z) # fake 이미지 생성
                D_real = D(images) #D먼저 학습. 진짜 이미지에 대한 확률값
                D_fake = D(fake_images.detach()) #가짜 이미지에 대한 확률값
            elif params['model'] == 'CGAN':
                fake_images = G(z, labels)
                D_real = D(images, labels)
                D_fake = D(fake_images.detach(), labels)

            d_loss, d_real_loss, d_fake_loss = D_loss(D_real, D_fake) #최종적인 loss를 구함

            #아래 세 개의 함수 통해서 backpropagation 진행
            D_optim.zero_grad()
            d_loss.backward()
            D_optim.step()

            ### update G ###
            #랜덤 노이즈 벡터 z를 생성
            z = torch.randn(params['batch_size'], params['z_dim']).to(device)
            # 모델 종류에 따라 다른 방식으로 가짜 이미지를 생성하고, 판별자를 통해 가짜 이미지의 예측값을 얻음
            if params['model'] == 'Vanilla' or params['model'] == 'DCGAN':
                fake_images = G(z)
                G_fake = D(fake_images)
            elif params['model'] == 'CGAN':
                fake_images = G(z, labels)
                G_fake = D(fake_images, labels)

            # G loss을 계산
            g_loss = G_loss(G_fake)

            # 아래 세 개의 함수 통해서 backpropagation 진행
            G_optim.zero_grad() #gradient 초기화
            g_loss.backward() #loss에 대한 gradient 계산
            G_optim.step() #파라미터 update

            writer.add_scalar("Batch/G_Loss", g_loss.item(), global_steps)
            writer.add_scalar("Batch/D_Loss", d_loss.item(), global_steps)

            global_steps += 1 #global_steps을 1씩 증가 시킴
            if (global_steps) % 300 == 0: # global_steps이 300의 배수일 때마다 실행
                print('Epoch [{}], Step [{}], G_Loss: {:.4f}, D_Loss: {:.4f}'.format(epoch+1, global_steps, g_loss.item(), d_loss.item()))
                # 생성자와 판별자를 eval로 설정
                G.eval()
                D.eval()
                # 모델 종류에 따라 다른 방식으로 가짜 이미지를 생성
                if params['model'] == 'Vanilla' or params['model'] == 'DCGAN':
                    fake_images = G(eval_z)
                elif params['model'] == 'CGAN':
                    fake_images = G(eval_z, eval_c)
                    # 가짜 이미지를 jpg 파일로 저장
                save_image(to_img(fake_images), images_dir+f'/gen_imgs_{global_steps}.jpg') #fake이미지를 jpg 파일로 저장

        G_save_path = checkpoint_dir + '/epoch_' + str(epoch + 1) + '_G.pth'
        D_save_path = checkpoint_dir + '/epoch_' + str(epoch + 1) + '_D.pth'
        torch.save({'epoch': epoch + 1, 'model_state_dict': G.state_dict()}, G_save_path)
        torch.save({'epoch': epoch + 1, 'model_state_dict': D.state_dict()}, D_save_path)
        training_time = (time.time() - start_time) / 60
        print('========================================')
        print("epoch:", epoch + 1, "/ global_steps:", global_steps)
        print(f'LOSS value G : {g_loss:.4f} / D(r, f) : {d_loss:.4f} ({d_real_loss:.4f} , {d_fake_loss:.4f})')
        print("training_time: %.2f minutes" % training_time)

        epoch += 1

if __name__ == '__main__':
    main()