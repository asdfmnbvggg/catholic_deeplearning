import warnings
warnings.filterwarnings("ignore")
import time
import gradio as gr
from threading import Thread
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
from langchain.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from transformers import pipeline

class args:
    model_name_or_path = "yongzx/gpt2-finetuned-oscar-ko"  # 학습시킨 모델의 체크포인트 혹은 허깅페이스 모델 이름
    prompt = "./prompt.txt"  # 모델에 넣어줄 프롬프트 경로
    cache_dir = "./model"  # 허깅페이스 모델 저장경로
    model_revision = "main"
    config_name=None

def initialize_model():
    global prompt_chain, llm_chain, streamer, model
    config = AutoConfig.from_pretrained(
        args.config_name if args.config_name else args.model_name_or_path,
        cache_dir=args.cache_dir,
        revision=args.model_revision,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True)
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        config=config,
        cache_dir=args.cache_dir,
        revision=args.model_revision,
        device_map="auto",
    )
    
    text_generation_pipeline = pipeline(  # 파이프라인 설정
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        return_full_text=False,
        streamer=streamer,
        eos_token_id = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")],  # 문장의 끝을 나타내는 토큰 설정
        max_new_tokens = 100 # 최대 생성 토큰 수 설정
    )
    llm_chain = HuggingFacePipeline(pipeline=text_generation_pipeline)   # Hugging Face의 텍스트 생성 파이프라인을 LangChain과 연동

    with open(args.prompt, "r") as f:   # 프롬프트 텍스트 파일 읽기
        prompt_template = f.read()
    prompt_chain = PromptTemplate(
        input_variables=["before_input", "before_response", "current_input"],  # 프롬프트 내 변수 설정
        template=prompt_template  
    )
    
class InputHistory:  # 대화 이력 클래스
    before_input=None
    before_response=None
    current_input=None

def initialize_history():
    InputHistory.before_input = "이전 대화 없음"    # 초기 이전 대화 설정
    InputHistory.before_response = "이전 대화 없음" # 초기 이전 응답 설정
    InputHistory.current_input = None  # 초기 현재 입력 설정

def update_history(response):   # 대화가 진행될 때마다 이력 업데이트
    InputHistory.before_input = InputHistory.current_input  # 현재 입력을 이전 입력으로 업데이트
    InputHistory.before_response = response  # 현재 응답을 이전 응답으로 업데이트
    
def run_enhanced_llm_chain(message):
    llm_chain.invoke(message)   # LLM 체인에 메시지 전달하여 응답 생성


initialize_model()   # 모델 초기화
initialize_history()  # 대화 이력 초기화

def func(message, history):
    global model, llm_chain

    if message=='초기화':   # 사용자가 '초기화' 입력 시 대화 초기화
        initialize_history()
        yield "대화를 초기화 했습니다."  # 초기화 완료 메시지 반환
        return

    InputHistory.current_input = message   # 현재 입력 저장
    
    inputs = {
        'before_input': InputHistory.before_input,
        'before_response': InputHistory.before_response,
        'current_input': InputHistory.current_input
    }
        
    model_input = prompt_chain.invoke(inputs)   # 프롬프트 템플릿에 입력 데이터를 넣어 모델 입력 생성
    print(model_input)
    
    t = Thread(target=run_enhanced_llm_chain, args=(model_input,))
    t.start()
        
    history = ""   # 생성된 텍스트를 저장할 변수
    start_time = time.time()
    for new_text in streamer:  # 토큰 단위로 생성된 텍스트를 받아와 history에 이어붙임. new_text는 그때그때 생성된 토큰
        history += new_text
        if "<|eot_id|>" in history:  # eos 토큰은 전달되어 출력되지 않도록 처리
            history = history.replace("<|eot_id|>", "")
        yield history
        
    end_time = time.time()-start_time
    history += f"\n\n[all end time >> {end_time:.2f}s]"
    yield history
    update_history(history)
    print("this is history", history)
    
    print(end_time)
    time.sleep(0.1)


demo = gr.ChatInterface(
    fn=func, 
    chatbot=gr.Chatbot(height=600),
    textbox=gr.Textbox(placeholder='AI 모델과 대화를 시작해 보세요', container=True, scale=10),
    title="NLP Lecture",
    description='## LLM-based Chatbot\n\n- "**초기화**"를 입력하면 대화가 초기화됩니다.',
    theme="gradio/soft",
    retry_btn=None,
    undo_btn="Delete",
    clear_btn="Clear",
)
demo.launch(share=True, debug=True)