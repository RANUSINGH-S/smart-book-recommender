import streamlit as st
import pickle
import pandas as pd
import json
import os

# -----------------------------------
# PAGE CONFIG
# -----------------------------------

st.set_page_config(
    page_title="Smart Book Recommendation System",
    layout="wide"
)

# -----------------------------------
# LOAD DATA
# -----------------------------------

df = pickle.load(
    open('../models/books.pkl', 'rb')
)

similarity = pickle.load(
    open('../models/similarity.pkl', 'rb')
)

# -----------------------------------
# CREATE HISTORY FILE
# -----------------------------------

os.makedirs('user_data', exist_ok=True)

if not os.path.exists('../user_data/history.json'):

    with open('../user_data/history.json', 'w') as f:

        json.dump({}, f)

# -----------------------------------
# SAVE HISTORY FUNCTION
# -----------------------------------

def save_history(book):

    with open(
        '../user_data/history.json',
        'r'
    ) as f:

        data = json.load(f)

    if 'recommended' not in data:

        data['recommended'] = []

    if book not in data['recommended']:

        data['recommended'].append(book)

    with open(
        '../user_data/history.json',
        'w'
    ) as f:

        json.dump(data, f)

# -----------------------------------
# RECOMMEND FUNCTION
# -----------------------------------

def recommend(book_name):

    book_name = book_name.lower()

    matches = df[
        df['title'].str.lower().str.contains(
            book_name,
            na=False
        )
    ]

    if len(matches) == 0:
        return []

    index = matches.index[0]

    distances = similarity[index]

    books_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: (
            x[1] +
            df.iloc[x[0]]['popularity_score'] * 0.02
        )
    )[1:11]

    recommendations = []

    for i in books_list:

        recommendations.append({

            'Title': df.iloc[i[0]]['title'],
            'Author': df.iloc[i[0]]['authors'],
            'Rating': df.iloc[i[0]]['average_rating'],
            'Language': df.iloc[i[0]]['language_code'],
            'Pages': df.iloc[i[0]]['num_pages'],
            'Mood': df.iloc[i[0]]['mood'],
            'Level': df.iloc[i[0]]['reading_level']

        })

    return recommendations

# -----------------------------------
# TITLE
# -----------------------------------

st.title("Smart Book Recommendation System")

st.write(
    "Get personalized book recommendations using AI-powered similarity."
)

# -----------------------------------
# SIDEBAR FILTERS
# -----------------------------------

st.sidebar.header("Filters")

language = st.sidebar.selectbox(
    "Select Language",
    ['All'] + sorted(
        list(df['language_code'].dropna().unique())
    )
)

reading_level = st.sidebar.selectbox(
    "Reading Level",
    ['All'] + sorted(
        list(df['reading_level'].dropna().unique())
    )
)

mood = st.sidebar.selectbox(
    "Mood",
    ['All'] + sorted(
        list(df['mood'].dropna().unique())
    )
)

# -----------------------------------
# SEARCH BOX
# -----------------------------------

selected_book = st.selectbox(
    "Select a Book",
    sorted(df['title'].dropna().unique())
)

# -----------------------------------
# RECOMMEND BUTTON
# -----------------------------------

if st.button("Recommend Books"):

    recommendations = recommend(selected_book)

    # FILTER LOGIC

    filtered_books = []

    for book in recommendations:

        score = 0

        if language == 'All' or book['Language'] == language:
            score += 1

        if reading_level == 'All' or book['Level'] == reading_level:
            score += 1

        if mood == 'All' or book['Mood'] == mood:
            score += 1

        # SMART FILTER MATCHING
        if score >= 2:
            filtered_books.append(book)

    # -----------------------------------
    # DISPLAY RESULTS
    # -----------------------------------

    st.subheader("Recommended Books")

    st.write(
        f"Found {len(filtered_books)} recommendations"
    )

    if len(filtered_books) == 0:

        st.warning(
            "No books found with selected filters."
        )

    else:

        for book in filtered_books:

            save_history(book['Title'])

            with st.container():

                st.markdown("---")

                col1, col2 = st.columns([1, 3])

                # BOOK IMAGE
                with col1:

                    st.image(
                        "https://via.placeholder.com/120x180.png?text=Book",
                        width=120
                    )

                # BOOK DETAILS
                with col2:

                    st.subheader(book['Title'])

                    st.write(
                        f"✍ Author: {book['Author']}"
                    )

                    st.write(
                        f"⭐ Rating: {book['Rating']}"
                    )

                    st.write(
                        f"🌍 Language: {book['Language']}"
                    )

                    st.write(
                        f"📘 Pages: {book['Pages']}"
                    )

                    st.write(
                        f"😊 Mood: {book['Mood']}"
                    )

                    st.write(
                        f"📚 Reading Level: {book['Level']}"
                    )

# -----------------------------------
# POPULAR BOOKS
# -----------------------------------

st.header("Popular Books")

popular = df.sort_values(
    'popularity_score',
    ascending=False
).head(10)

for i, row in popular.iterrows():

    st.write(
        f"⭐ {row['title']} by {row['authors']}"
    )

# -----------------------------------
# RECOMMENDATION HISTORY
# -----------------------------------

st.sidebar.header("Recommendation History")

with open(
    '../user_data/history.json',
    'r'
) as f:

    history = json.load(f)

if 'recommended' in history:

    for item in history['recommended'][-10:]:

        st.sidebar.write(item)