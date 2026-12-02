import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

st.set_page_config(page_title="Помощник на учители", layout="wide")
st.title("Помощник на учители")

if "lessons" not in st.session_state:
    st.session_state.lessons = []

if "grades" not in st.session_state:
    st.session_state.grades = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": "Здравейте! Питайте ме за каквото пожелаете — уроци, задачи, обяснения, ученици, оценки или общи въпроси.",
        }
    ]


@st.cache_resource(show_spinner="Зареждане на локалния модел за чатбота...")
def load_local_bot():
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
    )
    model.eval()
    return tokenizer, model


def generate_local_reply(user_message: str, lessons: list, grades: list) -> str:
    tokenizer, model = load_local_bot()

    context_parts = []
    if lessons:
        recent_lessons = ", ".join(
            [f"{x['Клас']} {x['Предмет']}: {x['Тема']}" for x in lessons[-5:]]
        )
        context_parts.append(f"Последни въведени уроци: {recent_lessons}.")
    if grades:
        df_g = pd.DataFrame(grades)
        avg_val = round(df_g["Оценка"].mean(), 2)
        context_parts.append(
            f"Въведени оценки: {len(grades)} броя, общ среден успех: {avg_val}."
        )

    context_text = " ".join(context_parts) if context_parts else "Няма въведени данни още."

    messages = [
        {
            "role": "system",
            "content": (
                "Ти си полезен помощник за учители. Отговаряй ясно, полезно и директно "
                "на въпроса на потребителя, независимо от темата. "
                f"Контекст от системата: {context_text}"
            ),
        },
        {"role": "user", "content": user_message},
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer([prompt_text], return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )

    new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return reply if reply else "Не успях да генерирам отговор. Опитайте да формулирате въпроса по друг начин."


tab1, tab2, tab3 = st.tabs(["Уроци", "Ученици и оценки", "Чатбот"])

with tab1:
    st.header("Въвеждане на уроци")

    with st.form("lesson_form", clear_on_submit=True):
        col1, col2 = st.columns(2)
        with col1:
            subject = st.text_input("Предмет", placeholder="Напр. Математика, Информатика, История")
            grade_level = st.text_input("Клас", placeholder="Напр. 9.а")
        with col2:
            topic = st.text_input("Тема на урока", placeholder="Напр. Линейни функции")
            lesson_date = st.date_input("Дата")

        notes = st.text_area("Бележки / цели на урока", placeholder="Кратък план, домашна или важни акценти...")
        submitted_lesson = st.form_submit_button("Запази урока")

        if submitted_lesson:
            if subject.strip() and topic.strip():
                st.session_state.lessons.append(
                    {
                        "Дата": str(lesson_date),
                        "Клас": grade_level.strip(),
                        "Предмет": subject.strip(),
                        "Тема": topic.strip(),
                        "Бележки": notes.strip(),
                    }
                )
                st.success("Урокът е добавен!")
            else:
                st.warning("Моля, въведете поне предмет и тема на урока.")

    st.subheader("Списък с въведени уроци")
    if st.session_state.lessons:
        st.dataframe(pd.DataFrame(st.session_state.lessons), use_container_width=True)
    else:
        st.info("Все още няма въведени уроци.")

with tab2:
    st.header("Въвеждане на ученици и оценки")

    lesson_options = [
        f"{item['Клас']} | {item['Предмет']} – {item['Тема']}"
        for item in st.session_state.lessons
    ]

    with st.form("grade_form", clear_on_submit=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            student_name = st.text_input("Име на ученика", placeholder="Напр. Иван Петров")
        with col2:
            score = st.number_input("Оценка (2.00 – 6.00)", min_value=2.0, max_value=6.0, value=5.5, step=0.25)
        with col3:
            if lesson_options:
                selected_lesson = st.selectbox("Свързан урок", lesson_options)
            else:
                selected_lesson = st.text_input("Тема / изпитване", placeholder="Напр. Контролна работа №1")

        comment = st.text_input("Коментар към оценката", placeholder="По избор...")
        submitted_grade = st.form_submit_button("Добави оценка")

        if submitted_grade:
            if student_name.strip():
                st.session_state.grades.append(
                    {
                        "Ученик": student_name.strip(),
                        "Урок / Изпитване": selected_lesson,
                        "Оценка": float(score),
                        "Коментар": comment.strip(),
                    }
                )
                st.success("Оценката е записана!")
            else:
                st.warning("Моля, въведете име на ученика.")

    st.subheader("Дневник с оценки")
    if st.session_state.grades:
        grades_df = pd.DataFrame(st.session_state.grades)
        st.dataframe(grades_df, use_container_width=True)

        avg_by_student = (
            grades_df.groupby("Ученик", as_index=False)["Оценка"]
            .mean()
            .round(2)
            .rename(columns={"Оценка": "Среден успех"})
        )
        st.subheader("Среден успех по ученик")
        st.dataframe(avg_by_student, use_container_width=True)
    else:
        st.info("Все още няма въведени оценки.")

with tab3:
    st.header("Чатбот помощник")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    user_prompt = st.chat_input("Напишете каквото искате да попитате...")

    if user_prompt:
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.write(user_prompt)

        try:
            reply = generate_local_reply(
                user_prompt,
                st.session_state.lessons,
                st.session_state.grades,
            )
        except Exception as e:
            reply = f"Грешка при генериране на отговор с локалния модел: {e}"

        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.write(reply)
