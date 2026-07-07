# Deep Learning HW Summary

이 저장소는 딥러닝 수업 과제에서 수행한 모델 구현 및 실험 내용을 정리한 저장소입니다.
각 HW에서는 이미지 분류, 객체 탐지, 얼굴 유사도 검색, 자연어 처리, 기계번역, 생성 모델, Transformer fine-tuning, LLM prompting 등 다양한 딥러닝 모델을 구현하고 성능을 비교하였습니다.

---

## HW1. MNIST Classification - MLP

### 모델 개요

HW1에서는 MNIST 손글씨 숫자 분류를 위해 Fully Connected Layer 기반의 MLP 모델을 구현하였다.
28×28 크기의 이미지를 1차원 벡터로 변환한 뒤, 여러 개의 Linear Layer를 통과시켜 0부터 9까지의 숫자 class를 예측하는 구조이다.

### 구현 모델

* MLP / DNN 기반 이미지 분류 모델
* 입력: MNIST 손글씨 이미지
* 출력: 0~9 숫자 class
* 주요 구조:

  * Flatten
  * Fully Connected Layer
  * ReLU activation
  * Dropout
  * Output Layer

### 실험 내용

MNIST 데이터셋을 대상으로 MLP 모델의 분류 성능을 확인하였다.
Dropout과 L2 regularization을 적용하여 overfitting을 완화하고, Adam optimizer를 사용해 학습을 진행하였다.
실험에서는 learning rate, batch size, epoch 등의 학습 조건을 설정한 뒤 validation accuracy를 기준으로 모델 성능을 평가하였다.

### 학습한 점

기본적인 인공신경망 구조를 이미지 분류 문제에 적용하는 방법을 이해하였다.
또한 Dropout과 L2 regularization이 모델의 일반화 성능에 어떤 영향을 주는지 확인하였다.

---

## HW2. CIFAR-10 Classification - LeNet / ResNet

### 모델 개요

HW2에서는 CIFAR-10 이미지 분류를 위해 CNN 기반 모델인 LeNet과 ResNet32를 구현하였다.
LeNet은 기본적인 convolution-pooling 구조를 사용하는 CNN 모델이고, ResNet은 residual connection을 활용하여 더 깊은 신경망을 안정적으로 학습할 수 있도록 설계된 모델이다.

### 구현 모델

* LeNet
* ResNet32
* 입력: CIFAR-10 이미지
* 출력: 10개 class

### 실험 내용

CIFAR-10 데이터셋을 대상으로 LeNet과 ResNet32의 이미지 분류 성능을 비교하였다.
기본 CNN 구조와 residual connection을 적용한 깊은 CNN 구조의 차이를 확인하였다.
또한 RandomCrop, RandomHorizontalFlip과 같은 data augmentation을 적용하여 데이터 증강이 모델 성능에 미치는 영향을 실험하였다.

### 학습한 점

CNN의 기본 구조와 residual connection의 역할을 비교하며 이해할 수 있었다.
단순한 CNN보다 깊은 구조의 모델이 더 복잡한 이미지 특징을 학습할 수 있으며, data augmentation이 이미지 분류 성능 향상에 도움이 된다는 점을 확인하였다.

---

## HW3. Face Similarity Search - InsightFace / ArcFace

### 모델 개요

HW3에서는 InsightFace의 ArcFace embedding을 활용하여 얼굴 유사도 검색 모델을 구현하였다.
입력 얼굴 이미지를 embedding vector로 변환한 뒤, target celebrity의 embedding과 cosine similarity를 계산하여 가장 유사한 이미지를 찾는 방식이다.

### 구현 모델

* InsightFace 기반 얼굴 embedding 추출 모델
* ArcFace embedding
* Cosine similarity 기반 얼굴 유사도 검색

### 실험 내용

여러 target celebrity를 기준으로 얼굴 유사도 검색을 수행하였다.
실험에서는 target celebrity와 similarity threshold를 변경하면서 검색 결과가 어떻게 달라지는지 확인하였다.
평가 지표로는 Accuracy@10과 Precision을 사용하여 상위 검색 결과의 정확도를 확인하였다.

### 학습한 점

이미지 분류처럼 class를 직접 예측하는 방식뿐 아니라, embedding vector를 활용해 유사도를 계산하는 방식도 딥러닝 모델에 활용될 수 있음을 확인하였다.
또한 threshold 설정이 검색 결과의 정확도와 포함 범위에 영향을 준다는 점을 이해하였다.

---

## HW4. Text Classification - TextCNN / Multi-channel TextCNN

### 모델 개요

HW4에서는 문장 분류를 위해 CNN 기반 자연어 처리 모델인 TextCNN과 Multi-channel TextCNN을 구현하였다.
문장을 word embedding으로 변환한 뒤, 다양한 filter size의 convolution layer를 적용하여 문장의 n-gram 특징을 추출하는 구조이다.

### 구현 모델

* TextCNN
* Multi-channel TextCNN
* Static embedding
* Non-static embedding
* Random embedding

### 실험 내용

MR 영화 리뷰 데이터와 SNIPS 데이터셋을 대상으로 문장 분류 실험을 진행하였다.
filter size, filter 개수, embedding channel 구성, dropout 등의 조건을 설정하고 모델 성능을 비교하였다.
Multi-channel TextCNN에서는 static embedding과 non-static embedding을 함께 사용하여 embedding 학습 방식에 따른 성능 차이를 확인하였다.

### 학습한 점

CNN이 이미지뿐만 아니라 텍스트 분류에도 활용될 수 있음을 확인하였다.
특히 다양한 크기의 convolution filter를 사용하면 문장 내 여러 길이의 표현을 학습할 수 있다는 점을 이해하였다.

---

## HW5. Object Detection - Faster R-CNN

### 모델 개요

HW5에서는 마스크 착용 여부와 관련된 객체 탐지를 위해 Faster R-CNN ResNet50-FPN 모델을 사용하였다.
Pretrained Faster R-CNN 모델을 불러온 뒤, 과제 데이터셋의 class 수에 맞게 classifier head를 수정하여 학습하였다.

### 구현 모델

* Faster R-CNN
* ResNet50-FPN backbone
* Pretrained object detection model fine-tuning

### 실험 내용

마스크 객체 탐지 데이터셋을 대상으로 bounding box와 class label을 예측하는 실험을 수행하였다.
confidence threshold와 IoU 기준을 적용하여 예측 결과가 실제 객체와 일치하는지 평가하였다.
AP, mAP 계열의 객체 탐지 평가 방식을 통해 detection 성능을 확인하였다.

### 학습한 점

이미지 전체를 하나의 class로 분류하는 image classification과 달리, object detection은 객체의 위치와 class를 동시에 예측해야 한다는 점을 학습하였다.
또한 pretrained detection model의 head를 수정하여 새로운 데이터셋에 fine-tuning하는 과정을 이해하였다.

---

## HW6. Image Generation - Vanilla GAN / DCGAN / CGAN

### 모델 개요

HW6에서는 Fashion-MNIST 이미지를 생성하기 위해 GAN 기반 모델을 구현하였다.
Generator는 random noise vector를 입력받아 이미지를 생성하고, Discriminator는 생성 이미지와 실제 이미지를 구분하도록 학습한다.

### 구현 모델

* Vanilla GAN
* DCGAN
* CGAN

### 실험 내용

Fashion-MNIST 데이터셋을 대상으로 세 가지 GAN 모델의 생성 결과를 비교하였다.
Vanilla GAN은 fully connected layer 기반으로 이미지를 생성하고, DCGAN은 convolution layer를 사용하여 이미지의 공간적 특징을 반영하였다.
CGAN은 class condition을 함께 입력하여 특정 class에 해당하는 이미지를 생성할 수 있도록 구성하였다.

### 학습한 점

GAN의 Generator와 Discriminator가 경쟁적으로 학습되는 구조를 이해하였다.
또한 convolution 구조와 condition 입력 여부에 따라 생성 이미지의 품질과 제어 가능성이 달라진다는 점을 확인하였다.

---

## HW7. Neural Machine Translation - Attention Seq2Seq

### 모델 개요

HW7에서는 영어-프랑스어 번역을 위해 Attention 기반 LSTM Seq2Seq 모델을 구현하였다.
Encoder는 입력 문장을 hidden state로 압축하고, Decoder는 attention mechanism을 통해 입력 문장의 중요한 부분을 참고하며 번역 문장을 생성한다.

### 구현 모델

* Encoder LSTM
* Attention Decoder LSTM
* Seq2Seq Neural Machine Translation model
* Teacher Forcing 적용

### 실험 내용

영어-프랑스어 병렬 문장 데이터를 사용하여 번역 모델을 학습하였다.
hidden size, teacher forcing ratio, batch size, learning rate 등의 하이퍼파라미터를 설정하고 번역 결과를 확인하였다.
Decoder에서는 encoder output과 현재 hidden state를 이용해 attention score를 계산하고, context vector를 생성하여 현재 출력 단어 예측에 반영하였다.

### 학습한 점

Seq2Seq 구조에서 Encoder와 Decoder의 역할을 이해하였다.
특히 attention mechanism을 통해 Decoder가 입력 문장의 전체 정보를 동일하게 사용하는 것이 아니라, 현재 생성해야 하는 단어와 관련 있는 입력 부분에 더 집중한다는 점을 확인하였다.

---

## HW8. Image Classification - Vision Transformer

### 모델 개요

HW8에서는 CIFAR-10 이미지 분류를 위해 pretrained Vision Transformer 모델을 fine-tuning하였다.
Vision Transformer는 이미지를 patch 단위로 나눈 뒤, 각 patch를 token처럼 처리하여 Transformer encoder에 입력하는 구조이다.

### 구현 모델

* Vision Transformer
* Pretrained `google/vit-base-patch16-224-in21k`
* Linear classifier fine-tuning

### 실험 내용

CIFAR-10 데이터셋을 대상으로 pretrained ViT 모델을 fine-tuning하였다.
이미지를 patch embedding으로 변환하고, CLS token의 representation을 사용하여 최종 class를 분류하였다.
learning rate, batch size, epoch 등의 학습 조건을 설정하고 CNN 기반 모델과 다른 Transformer 기반 이미지 분류 방식을 실험하였다.

### 학습한 점

Transformer 구조가 자연어 처리뿐 아니라 이미지 분류에도 활용될 수 있음을 확인하였다.
또한 pretrained model을 불러와 새로운 데이터셋에 fine-tuning하는 transfer learning 과정을 이해하였다.

---

## HW9. Text Classification - Hugging Face Transformer

### 모델 개요

HW9에서는 MR 영화 리뷰 문장 분류를 위해 Hugging Face Transformer 기반 sequence classification 모델을 fine-tuning하였다.
AutoTokenizer와 AutoModelForSequenceClassification을 사용하여 문장을 tokenization하고, pretrained Transformer 모델을 분류 문제에 맞게 학습하였다.

### 구현 모델

* Hugging Face Transformer sequence classification model
* AutoTokenizer
* AutoModelForSequenceClassification
* Trainer API 기반 fine-tuning

### 실험 내용

MR 영화 리뷰 데이터를 train, validation, test로 나누어 문장 분류 실험을 진행하였다.
문장을 tokenizer로 전처리하고 max sequence length를 설정한 뒤, Trainer API를 사용하여 모델 학습과 평가를 수행하였다.
accuracy를 기준으로 감성 분류 성능을 확인하였다.

### 학습한 점

Hugging Face 라이브러리를 활용해 pretrained Transformer 모델을 손쉽게 fine-tuning하는 방법을 익혔다.
또한 tokenization, attention mask, sequence classification head 등 Transformer 기반 문장 분류 모델의 기본 흐름을 이해하였다.

---

## HW10. LLM Prompting / GPT2 Chatbot Demo

### 모델 개요

HW10에서는 LLM prompting을 활용한 감성 분석과 GPT2 기반 챗봇 데모를 구현하였다.
기존 과제들과 달리 직접 모델을 처음부터 학습하기보다는, pretrained LLM을 활용하여 prompt 구성과 대화형 인터페이스를 실험하였다.

### 구현 모델 및 기능

* GPT-3.5 기반 few-shot sentiment classification
* GPT2 기반 한국어 챗봇 데모
* Gradio ChatInterface

### 실험 내용

Few-shot prompt를 구성하여 입력 문장의 감성을 Positive, Negative, Neutral 중 하나로 분류하였다.
또한 GPT2 기반 한국어 생성 모델을 불러와 Gradio 인터페이스에서 대화형 챗봇 형태로 실행하였다.
실험에서는 prompt 예시 구성, temperature 설정, 대화 이력 반영 여부에 따라 LLM 응답이 어떻게 달라지는지 확인하였다.

### 학습한 점

LLM은 모델 구조를 직접 설계하지 않아도 prompt 구성에 따라 다양한 NLP task를 수행할 수 있음을 확인하였다.
또한 Gradio를 활용하여 모델을 간단한 웹 데모 형태로 배포하는 과정을 이해하였다.

---

## Overall Summary

| HW   | Task                   | Model                           |
| ---- | ---------------------- | ------------------------------- |
| HW1  | Image Classification   | MLP                             |
| HW2  | Image Classification   | LeNet, ResNet32                 |
| HW3  | Face Similarity Search | InsightFace, ArcFace            |
| HW4  | Text Classification    | TextCNN, Multi-channel TextCNN  |
| HW5  | Object Detection       | Faster R-CNN                    |
| HW6  | Image Generation       | Vanilla GAN, DCGAN, CGAN        |
| HW7  | Machine Translation    | Attention Seq2Seq LSTM          |
| HW8  | Image Classification   | Vision Transformer              |
| HW9  | Text Classification    | Hugging Face Transformer        |
| HW10 | LLM Application        | GPT-3.5 Prompting, GPT2 Chatbot |

---

## What I Learned

이 과제를 통해 딥러닝의 주요 모델 구조를 다양한 문제에 적용해볼 수 있었다.
초기 과제에서는 MLP와 CNN을 활용하여 이미지 분류의 기본 구조를 학습하였고, 이후 ResNet, Faster R-CNN, Vision Transformer와 같이 더 복잡한 이미지 모델을 실험하였다.

자연어 처리 과제에서는 TextCNN, Seq2Seq Attention, Hugging Face Transformer를 구현하며 문장 분류와 기계번역 문제를 다루었다.
이를 통해 텍스트 데이터를 embedding으로 변환하고, 문맥 정보를 반영하여 분류 또는 생성 결과를 만드는 과정을 이해하였다.

또한 GAN을 활용한 이미지 생성과 LLM prompting 실험을 통해 딥러닝 모델이 단순한 분류를 넘어 생성, 검색, 대화형 서비스까지 확장될 수 있음을 확인하였다.
각 과제에서 모델 구조, 하이퍼파라미터, 평가 지표를 비교하며 모델 성능을 분석하는 경험을 쌓을 수 있었다.
