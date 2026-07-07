import openai

# Set your OpenAI API key
openai.api_key = "API 키"

def main():

    # Function to call the GPT-3.5 model for sentiment analysis
    def make_template(text):
        template = ""
        template += "You are an expert in sentiment analysis. Classify the sentiment as Positive, Negative, or Neutral.\n" #넌 이것에 대한 전문가야. 이렇게 분류해야해.

        # implement the in-context learning (few-shot)
        #여기에 example하고 샘플 추가해주면 됨. 여기에 예시 지어서 추가. 3개 이상.
        template += "Examples:\n"
        template += "Review: “A thrilling, edge-of-your-seat masterpiece with phenomenal acting.”\npositive\n"
        template += "Review: “The plot was predictable and the characters were incredibly dull.”\nnegative\n"
        template += "Review: “An emotional rollercoaster — beautifully written and visually stunning.”\npositive\n\n"

        template += "Please classify the sentiment of the following text: " #마지막에 출력되는 프롬프트 들어가 있음. 주어진 문장의 프롬프트 출력해라.

        return template + text

    def analyze_sentiment(template):
        response = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": ""},
                {"role": "user", "content": template}
            ],
            temperature=0
        )
        return response.choices[0].message.content

    # Sample texts for sentiment analysis 5개의 리뷰 존재 이를 이용해서 템플릿을 만들음.
    data = [
        "I love this product, it's absolutely amazing!",
        "This is the worst service I have ever experienced.",
        "The movie was okay, not too bad but not great either.",
        "I'm extremely satisfied with the outcome!",
        "The package arrived late and it was damaged."
    ]

    # Running sentiment analysis on the sample texts
    for i, text in enumerate(data):
        template = make_template(text) #이를 이용해서 템플릿을 만들음.
        sentiment = analyze_sentiment(template)
        print(f"Text {i+1}: {text}\nSentiment: {sentiment}\n") #답을 해줌.

if __name__ == '__main__':
    main()