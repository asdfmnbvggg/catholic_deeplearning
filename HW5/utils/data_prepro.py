import os
from bs4 import BeautifulSoup
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch

class MaskDataset(object):
    def __init__(self, transforms, image_dir_path, annotation_dir_path): #class 초기화
        '''
        path: path to train folder or test folder
        '''
        # transform module과 img path 경로를 정의
        self.transforms = transforms #이미지에 적용할 전처리 함수
        self.image_dir_path = image_dir_path #파일 저장 경로
        self.annotation_dir_path = annotation_dir_path
        self.imgs = list(sorted(os.listdir(self.image_dir_path))) #파일 이름 정렬해 리스트로 저장


    def __getitem__(self, idx): #special method. item 가져오기
        # load images ad masks
        file_image = self.imgs[idx] #idx의 item을 가져옴
        file_label = self.imgs[idx][:-3] + 'xml'
        img_path = os.path.join(self.image_dir_path, file_image)

        label_path = os.path.join(self.annotation_dir_path, file_label)
        img = Image.open(img_path).convert("RGB") #image를 rgb로 변환
        #Generate Label
        target = generate_target(label_path) #target data를 추출

        if self.transforms is not None: #데이터 전처리가 선언되어 있다면 이것을 이미지에 적용시켜줌
            img = self.transforms(img)

        return img, target

    def __len__(self):
        return len(self.imgs)


def generate_box(obj):
    xmin = float(obj.find('xmin').text)
    ymin = float(obj.find('ymin').text)
    xmax = float(obj.find('xmax').text)
    ymax = float(obj.find('ymax').text)

    return [xmin, ymin, xmax, ymax]

#결과값 1 2 3으로 출력(1은
def generate_label(obj):
    if obj.find('name').text == "without_mask": #마스크 착용하지 않음
        return 1

    elif obj.find('name').text == "with_mask": #마스크를 정확하게 착용하고 있음
        return 2

    elif obj.find('name').text == "mask_weared_incorrect": #마스크를 잘못착용하고있음
        return 3


def generate_target(file):
    with open(file) as f: #파일 열고 저장
        data = f.read() #파일을 data에 저장
        soup = BeautifulSoup(data, "html.parser")
        objects = soup.find_all("object")

        boxes = []
        labels = []
        for i in objects:
            boxes.append(generate_box(i)) #box 정보 계산하여 boxes 리스트에 추가
            labels.append(generate_label(i)) #label 정보 계산하여 labels 리스트에 추가

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels

        return target #box랑 label return 해줌


def plot_image_from_output(img, annotation):
    img = img.cpu().permute(1, 2, 0)

    fig, ax = plt.subplots(1)
    ax.imshow(img)

    for idx in range(len(annotation["boxes"])):
        xmin, ymin, xmax, ymax = annotation["boxes"][idx]

        if annotation['labels'][idx] == 1:  # without_mask
            rect = patches.Rectangle((xmin, ymin), (xmax - xmin), (ymax - ymin), linewidth=1, edgecolor='r',
                                     facecolor='none')

        elif annotation['labels'][idx] == 2:  # with_mask
            rect = patches.Rectangle((xmin, ymin), (xmax - xmin), (ymax - ymin), linewidth=1, edgecolor='g',
                                     facecolor='none')

        else:  # mask_weared_incorrect

            rect = patches.Rectangle((xmin, ymin), (xmax - xmin), (ymax - ymin), linewidth=1, edgecolor='orange',
                                     facecolor='none')

        ax.add_patch(rect)

    plt.show()

def collate_fn(batch):
    return tuple(zip(*batch))