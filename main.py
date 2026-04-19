import re

from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import re

# Анализатор настроения
sentiment_analyzer = pipeline("sentiment-analysis", model="blanchefort/rubert-base-cased-sentiment")

# Генератор текста (без pipeline)
tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")

app = Flask(__name__)


def generate_recommendation(mood):
    # Формируем запрос для модели (добавлен пробел перед {mood})
    prompt = (f"Посоветуй один популярный фильм для человека, у которого {mood} настроение. "
              f"Назови только один фильм, без комментариев и описания.")

    inputs = tokenizer.encode(prompt, return_tensors="pt")

    outputs = model.generate(
        inputs,  # ← исправлено: убрали **
        max_length=65,
        do_sample=True,
        top_p=0.7,
        temperature=0.5,
        num_return_sequences=1,
    )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Убираем промпт из ответа
    return text[len(prompt):].strip()

def extract_film_title(generated_text:str) -> str:
    if not generated_text:
        return ""


    match = re.search(r"«([^»]{2,100})»" ,generated_text)
    if match:
        return match.group(1)
    return generated_text.strip().splitlines()[0] [:80].strip()

@app.route('/', methods=['GET', 'POST'])
def index():
    recommendation = ""
    user_text = ""

    if request.method == 'POST':
        user_text = request.form['message']

        # Анализ настроения
        result = sentiment_analyzer(user_text)[0]
        label = result["label"]

        # Определяем настроение и получаем рекомендацию
        if label == "POSITIVE":
            mood = "отличное"
        elif label == "NEGATIVE":
            mood = "грустное"
        else:
            mood = "нейтральное"

        # Генерируем рекомендацию для любого настроения
        ai_text = extract_film_title(generate_recommendation(mood))
        recommendation = f"Настроение: {mood}<br>Рекомендация: {ai_text}"

    return render_template('index.html', user_text=user_text, recommendation=recommendation)


if __name__ == '__main__':
    app.run(debug=True)