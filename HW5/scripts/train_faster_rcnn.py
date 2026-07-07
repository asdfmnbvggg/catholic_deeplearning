import time
import sys
import yaml
import random
import os
import tqdm
import torchvision
from torchvision import transforms
import torch
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.utils.tensorboard import SummaryWriter
from DL_Lecture.utils.data_prepro import MaskDataset, collate_fn
from DL_Lecture.utils.metrics import get_batch_statistics, ap_per_class
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

def main():

    if len(sys.argv) >= 2: #직접 설정 파일을 지정하거나 지정하지 않은 경우 기본 설정 파일을 사용하도록 설정함
        params_filename = sys.argv[1]
        print(sys.argv)
    else:
        params_filename = '../config/mask_faster_rcnn.yaml' #기본 설정 파일

    with open(params_filename, 'r', encoding="UTF8") as f: #yaml형식의 데이터를 처리하기 위해 사용
        params = yaml.safe_load(f)

    # 랜덤 시드 세팅
    if 'random_seed' in params:
        seed = params['random_seed'] #seed값이 존재하면 해당 값을 seed 변수에 저장
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():#CUDA를 사용할 수 있는 GPU가 있는지 확인
            torch.cuda.manual_seed_all(seed)

    #CUDA 라이브러리 성능을 최적화함
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(device) #설정된 디바이스 종류 출력. 모델이 CPU나 GPU 중 어디에 실행되는지 확인 가능
    torch.backends.cudnn.benchmark = True #내부 알고리즘 중 실행 속도 최적화 가능한 알고리즘 선택

    # 데이터 로드
    if params['task'] == "Mask":
        # 데이터 개수
        print('train 데이터 annotations 수 : {}'.format(len(os.listdir(params['data_files']['annotation_file']))))
        print('train 데이터 images 수 : {}'.format(len(os.listdir(params['data_files']['image_file']))))
        print('val 데이터 annotations 수 : {}'.format(len(os.listdir(params['data_files']['annotation_val_file']))))
        print('val 데이터 images 수 : {}'.format(len(os.listdir(params['data_files']['image_val_file']))))

        data_transform = transforms.Compose([  # transforms.Compose : list 내의 작업을 연달아 할 수 있게 호출하는 클래스
            transforms.ToTensor()  # ToTensor : numpy 이미지에서 torch 이미지로 변경
        ])

        train_data = MaskDataset(data_transform, params['data_files']['image_file'], params['data_files']['annotation_file']) #데이터 전처리
        val_data = MaskDataset(data_transform, params['data_files']['image_val_file'], params['data_files']['annotation_val_file'])

    # 배치 단위로 네트워크에 데이터를 넘겨주는 Data loader
    train_loader = torch.utils.data.DataLoader(train_data, params['batch_size'], collate_fn=collate_fn)
    dev_loader = torch.utils.data.DataLoader(val_data, params['batch_size'], collate_fn=collate_fn)

    # 학습 모델 생성

    def get_model_instance_segmentation(num_classes):
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
        # get number of input features for the classifier
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        # replace the pre-trained head with a new one
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

        return model

    model = get_model_instance_segmentation(4).to(device) # 모델을 지정한 device로 올려줌

    optimizer = torch.optim.SGD(model.parameters(), lr=params['lr'], momentum=params['momentum'], weight_decay=params['l2_reg_lambda'])  # model.parameters -> 가중치 w들을 의미

    #timestamp 폴더에 저장
    timestamp = str(int(time.time()))
    out_dir = os.path.abspath((os.path.join(os.path.curdir, "runs", timestamp)))
    checkpoint_dir = os.path.abspath(os.path.join(out_dir, "checkpoints"))
    summary_dir = os.path.join(out_dir, "summaries")

    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    writer = SummaryWriter(summary_dir) # TensorBoard를 위한 초기화
     # training 시작
    start_time = time.time()
    global_steps = 0
    highest_val_mAP = 0.0
    print('========================================')
    print("Start training...")
    for epoch in range(params['max_epochs']): #epoch 반복 구문
        train_loss = 0
        train_batch_cnt = 0
        model.train()
        for imgs, annotations in train_loader:

            imgs = list(img.to(device) for img in imgs) #각 이미지를 batch에서 추출하고 이를 설정된 device로 이동
            annotations = [{k: v.to(device) for k, v in t.items()} for t in annotations] #annotations dic을 반복하며 같은 디바이스에서 처리되게 도와줌
            loss_dict = model(imgs, annotations) #모델에 이미지와 annotations을 입력으로 받고 결과로 loss dic을 받음
            losses = sum(loss for loss in loss_dict.values()) #loss dic에서 모든 loss 값을 합산. 한 batch에 대한 총 loss 나타냄

            train_loss += losses.item()
            train_batch_cnt += 1

            losses.backward()# 가중치 w에 대해 loss를 미분
            optimizer.step()# 가중치들을 업데이트
            optimizer.zero_grad()

            writer.add_scalar("Batch/Loss", losses.item(), global_steps)

            global_steps += 1 #전체 훈련 과정에서 처리된 batch의 총 수를 나타냄
            if (global_steps) % 100 == 0: #global_steps이 100의 배수일 때마다 참이 됨
                print('Epoch [{}], Step [{}], Loss: {:.4f}'.format(epoch+1, global_steps, losses.item()))

        train_ave_loss = train_loss / train_batch_cnt # 학습 데이터의 평균 loss
        training_time = (time.time() - start_time) / 60
        writer.add_scalar("Train/Loss", train_ave_loss, epoch)
        print('========================================')
        print("epoch:", epoch + 1, "/ global_steps:", global_steps)
        print("training dataset average loss: %.3f" % train_ave_loss)
        print("training_time: %.2f minutes" % training_time)

        model.eval()
        def make_prediction(model, img, threshold):
            preds = model(img)
            for id in range(len(preds)):
                idx_list = []

                for idx, score in enumerate(preds[id]['scores']):#배열을 순회하며 각 scor,idx를 검사
                    if score > threshold: #score가 threshold보다 높으면 해당 idx를 idx_list에 추가함
                        idx_list.append(idx)

                preds[id]['boxes'] = preds[id]['boxes'][idx_list].cpu()
                preds[id]['labels'] = preds[id]['labels'][idx_list].cpu()
                preds[id]['scores'] = preds[id]['scores'][idx_list].cpu()

            return preds

        # validation (for early stopping ) / 여기서 실제 mlp를 구함
        labels = []
        preds_adj_all = []
        annot_all = []

        for imgs, annotations in dev_loader: #검증 데이터셋을 batch 단위로 load함
            imgs = list(img.to(device) for img in imgs)

            for t in annotations:
                labels += t['labels']

            with torch.no_grad():
                preds_adj = make_prediction(model, imgs, 0.5) #이미지 batch에 대한 예측 수행. 0.5는 최소 임계값임. 유효한 예측만을 반환
                preds_adj = [{k: v.to(torch.device('cpu')) for k, v in t.items()} for t in preds_adj]
                preds_adj_all.append(preds_adj)
                annot_all.append(annotations) #전체 검증 데이터셋에 대한 평가 수행시 사용

        sample_metrics = []
        for batch_i in range(len(preds_adj_all)):
            sample_metrics += get_batch_statistics(preds_adj_all[batch_i], annot_all[batch_i], iou_threshold=0.5)

        true_positives, pred_scores, pred_labels = [torch.cat(x, 0) for x in list(zip(*sample_metrics))]  # 배치가 전부 합쳐짐
        precision, recall, AP, f1, ap_class = ap_per_class(true_positives, pred_scores, pred_labels,
                                                           torch.tensor(labels))
        print(AP)
        val_mAP = torch.mean(AP)
        print(f'val_mAP : {val_mAP}')
        writer.add_scalar("Val/mAP", val_mAP, epoch)

        if val_mAP > highest_val_mAP:  # validation accuracy가 경신될 때
            save_path = checkpoint_dir + '/epoch_' + str(epoch + 1) + '.pth'
            torch.save({'epoch': epoch + 1,
                        'model_state_dict': model.state_dict()},
                       save_path) #학습 가능한 파리미터 포함하는  dic을 반환함

            save_path = checkpoint_dir + '/best.pth'
            torch.save({'epoch': epoch + 1,
                        'model_state_dict': model.state_dict()},
                       save_path)  # best accuracy에 도달할 때만 모델을 저장함으로써 early stopping
            highest_val_mAP = val_mAP #새로운 최고 성능 기록 업데이트
        epoch += 1


if __name__ == '__main__':
    main()