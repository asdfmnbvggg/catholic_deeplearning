import torch
import yaml
import sys
import os
from tqdm import tqdm
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import TensorDataset
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from DL_Lecture.utils.data_prepro import MaskDataset, collate_fn, plot_image_from_output

def main():
    print('ResNet for CIFAR10 evaluation')

    if len(sys.argv) >= 2:
        params_filename = sys.argv[1]
        print(sys.argv)
    else:
        params_filename = '../config/mask_faster_rcnn.yaml'

    with open(params_filename, 'r', encoding="UTF8") as f:
        params = yaml.safe_load(f)

    # GPU 사용이 가능하면 사용하고, 불가능하면 CPU 활용
    print("GPU Available:", torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    timestamp = "1715671405"
    out_dir = os.path.abspath((os.path.join(os.path.curdir, "runs", timestamp)))

    # 데이터 로드
    if params['task'] == "Mask":
        print('test 데이터 annotations 수 : {}'.format(len(os.listdir(params['data_files']['me_image_file_ann']))))
        print('test 데이터 images 수 : {}'.format(len(os.listdir(params['data_files']['me_image_file']))))

        data_transform = transforms.Compose([  # transforms.Compose : list 내의 작업을 연달아 할 수 있게 호출하는 클래스
            transforms.ToTensor()  # ToTensor : numpy 이미지에서 torch 이미지로 변경
        ])

        test_data = MaskDataset(data_transform, params['data_files']['image_test_file'],
                                         params['data_files']['annotation_test_file'])

        test_data_m = MaskDataset(data_transform, params['data_files']['me_image_file'], params['data_files']['me_image_file_ann'])


    test_loader = torch.utils.data.DataLoader(test_data, params['batch_size'], collate_fn=collate_fn)
    test_loader_m = torch.utils.data.DataLoader(test_data_m, params['batch_size'], collate_fn=collate_fn)
    # 학습 모델 생성

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=False)
    # get number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    # replace the pre-trained head with a new one
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 4)


    # 저장된 state 불러오기
    checkpoint_dir = os.path.abspath(os.path.join(out_dir, "checkpoints/best.pth"))

    # TODO : 세팅값 마다 save_path를 바꾸어 로드
    checkpoint = torch.load(checkpoint_dir) #모델의 checkpoint load
    model.load_state_dict(checkpoint['model_state_dict']) #모델을 이전에 저장된 상태로 복원
    model.to(device)
    model.eval()
    def make_prediction(model, img, threshold): #추론을 수행하고 결과를 필터링해 반환
        preds = model(img) #예측결과를 preds에 저장
        for id in range(len(preds)):
            idx_list = []

            for idx, score in enumerate(preds[id]['scores']):
                if score > threshold:
                    idx_list.append(idx)

            preds[id]['boxes'] = preds[id]['boxes'][idx_list].cpu()
            preds[id]['labels'] = preds[id]['labels'][idx_list].cpu()
            preds[id]['scores'] = preds[id]['scores'][idx_list].cpu()

        return preds

    with torch.no_grad(): #gradient를 비활성화해서 메모리 사용을 줄이고 연산 속도를 향상시킴

        for imgs, annotations in test_loader_m:
            imgs = list(img.to(device) for img in imgs)

            preds = make_prediction(model, imgs, 0.5)#함수를 호출하여 각 이미지에 대한 예측 수행

            _idx = 0
            print("Target labels : ", annotations[_idx]['labels'])
            print("Target boxes : ", annotations[_idx]['boxes'])  # 좌상단, 우하단
            plot_image_from_output(imgs[_idx], annotations[_idx]) #이미지를 시각화하는 함수를 호출. 해당 정보를 이미지 위에 그려줌.
            print("Prediction labels : ", preds[_idx]['labels'])
            print("Prediction boxes : ", preds[_idx]['boxes'])  # 좌상단, 우하단
            plot_image_from_output(imgs[_idx], preds[_idx]) #예측 결과를 이미지 위에 시각화하는 함수 호출. 이미지와 예측 결과를 입력으로 받아 예측된 bounding box와 label을 이미지위에 그림

if __name__ == "__main__":
    main()