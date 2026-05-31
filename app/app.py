import streamlit as st
import pickle
import pandas as pd
import json
import os
import requests

# -----------------------------------
# PAGE CONFIG
# -----------------------------------
st.set_page_config(
    page_title="Smart Book Recommendation System",
    page_icon="📚",
    layout="wide"
)

# -----------------------------------
# LOAD DATA & PATH MANAGEMENT
# -----------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))  
BASE_DIR = os.path.dirname(APP_DIR)                  
MODELS_DIR = os.path.join(BASE_DIR, "models")        
DATA_DIR = os.path.join(BASE_DIR, "user_data")        
HISTORY_PATH = os.path.join(DATA_DIR, "history.json") 

path_books = os.path.join(MODELS_DIR, 'books.pkl')
path_similarity = os.path.join(MODELS_DIR, 'similarity.pkl')

# --- UPDATED LOAD_DATA FUNCTION WITH AUTO-TRAINING FALLBACK ---
@st.cache_data(show_spinner="Running AI Training Pipeline... Please wait a moment while we build the recommendation matrices.")
def load_data():
    # Detect if the model artifacts are missing (as they will be on a fresh cloud instance)
    if not os.path.exists(path_books) or not os.path.exists(path_similarity):
        # Locate train.py dynamically
        train_script = os.path.join(APP_DIR, "train.py")
        if os.path.exists(train_script):
            import subprocess
            import sys
            # Dynamically execute the training script on the cloud instance container
            subprocess.run([sys.executable, train_script], check=True)
        else:
            st.error("❌ Critical Error: Training pipeline pipeline script ('train.py') not found!")
            st.stop()
            
    # Once generated or verified, safely load the binaries
    with open(path_books, 'rb') as f:
        books_df = pickle.load(f)
        
    with open(path_similarity, 'rb') as f:
        sim_matrix = pickle.load(f)
        
    return books_df, sim_matrix

# Execute the loader safely
df, similarity = load_data()
# -----------------------------------------------------------------

# Ensure popularity tracking index column exists
if 'popularity_score' not in df.columns:
    df['popularity_score'] = df['ratings_count'] if 'ratings_count' in df.columns else 0

# Set up user analytics logging folders
os.makedirs(DATA_DIR, exist_ok=True)
if not os.path.exists(HISTORY_PATH) or os.path.getsize(HISTORY_PATH) == 0:
    with open(HISTORY_PATH, 'w') as f:
        json.dump({"recommended": []}, f)

# -----------------------------------
# GOOGLE BOOKS REAL PHOTO FETCH API
# -----------------------------------
def fetch_real_book_cover(title, author):
    """Fetches real published book cover photos dynamically using the Google Books API"""
    try:
        # Create an optimized search query using title and author parameters
        query = f"intitle:{title} inauthor:{author}"
        url = f"https://www.googleapis.com/books/v1/volumes?q={requests.utils.quote(query)}&maxResults=1"
        
        response = requests.get(url, timeout=3).json()
        
        # Parse through the nested JSON response to extract image URLs
        if "items" in response:
            volume_info = response["items"][0].get("volumeInfo", {})
            image_links = volume_info.get("imageLinks", {})
            
            # Prefer crisp medium/thumbnail qualities over micro resolutions
            cover_url = image_links.get("thumbnail") or image_links.get("smallThumbnail")
            if cover_url:
                # Convert the URL to secure HTTPS protocols to avoid browser security blocks
                return cover_url.replace("http://", "https://")
    except Exception:
        pass
        
    # High-quality fallback background placeholder from Unsplash if book isn't indexed on Google
    return "https://images.unsplash.com/photo-1543002588-bfa74002ed7e?q=80&w=150&auto=format&fit=crop"

# -----------------------------------
# USER HISTORY TRUCKING
# -----------------------------------
def save_history(book_title):
    try:
        with open(HISTORY_PATH, 'r') as f:
            data = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        data = {"recommended": []}

    if 'recommended' not in data:
        data['recommended'] = []
        
    if book_title not in data['recommended']:
        data['recommended'].append(book_title)
        data['recommended'] = data['recommended'][-50:]
        with open(HISTORY_PATH, 'w') as f:
            json.dump(data, f)

# -----------------------------------
# FUZZY CONTAINER RECOMMENDATION ENGINE
# -----------------------------------
def recommend_with_filters(book_name, lang_filter, level_filter, mood_filter, target_k=10):
    book_name_lower = book_name.lower().strip()
    
    # Fuzzy match logic: tries direct equality, then falls back to substring containing searches
    matches = df[df['title'].str.lower() == book_name_lower]
    if matches.empty:
        matches = df[df['title'].str.lower().str.contains(book_name_lower, regex=False, na=False)]
        
    # Final global safety fallback: if string characters break down, look at the first 15 letters
    if matches.empty and len(book_name_lower) > 15:
        matches = df[df['title'].str.lower().str.contains(book_name_lower[:15], regex=False, na=False)]
        
    if matches.empty:
        return []
        
    idx = matches.index[0]
    distances = similarity[idx]
    
    enumerated_books = list(enumerate(distances))
    sorted_books = sorted(
        enumerated_books,
        reverse=True,
        key=lambda x: (x[1] + (df.iloc[x[0]].get('popularity_score', 0) * 0.02))
    )
    
    filtered_recommendations = []
    fallback_recommendations = []
    
    for i, score in sorted_books:
        if i == idx:
            continue  
            
        row = df.iloc[i]
        
        lang_match = (lang_filter == 'All' or row.get('language_code') == lang_filter)
        level_match = (level_filter == 'All' or row.get('reading_level') == level_filter)
        mood_match = (mood_filter == 'All' or row.get('mood') == mood_filter)
        
        match_count = sum([lang_match, level_match, mood_match])
        
        book_data = {
            'Title': row['title'],
            'Author': row.get('authors', 'Unknown'),
            'Rating': row.get('average_rating', 0.0),
            'Language': row.get('language_code', 'N/A'),
            'Pages': int(row.get('num_pages', 0)),
            'Mood': row.get('mood', 'General'),
            'Level': row.get('reading_level', 'General'),
            'MatchCount': match_count
        }
        
        if match_count == 3:
            filtered_recommendations.append(book_data)
        elif match_count >= 1:
            fallback_recommendations.append(book_data)
            
        if len(filtered_recommendations) >= target_k:
            break

    # Adaptive Fallback Activation Check
    if len(filtered_recommendations) == 0:
        fallback_recommendations = sorted(fallback_recommendations, key=lambda x: x['MatchCount'], reverse=True)
        return fallback_recommendations[:target_k]
        
    return filtered_recommendations[:target_k]

# -----------------------------------
# APP USER INTERFACE DASHBOARD
# -----------------------------------
st.title("Smart Book Recommendation System")
st.write("Discover personalized literature matched directly with your reading level and mood profile using hybrid AI embeddings.")

# SIDEBAR FILTERS
st.sidebar.header("🎯 Discovery Tuning")

language = st.sidebar.selectbox(
    "Select Language",
    ['All'] + sorted(list(df['language_code'].dropna().unique()))
)

reading_level = st.sidebar.selectbox(
    "Reading Level Filter",
    ['All'] + sorted(list(df['reading_level'].dropna().unique()))
)

mood = st.sidebar.selectbox(
    "Vibe / Mood Filter",
    ['All'] + sorted(list(df['mood'].dropna().unique()))
)

# CORE LOOKUP CONTAINER
selected_book = st.selectbox(
    "Select or Type a Book You Love:",
    sorted(df['title'].dropna().unique())
)

# -----------------------------------
# PIPELINE TRIGGER GENERATION
# -----------------------------------
if st.button("Generate Recommendations", type="primary"):
    with st.spinner("Connecting with Google servers and loading real book covers..."):
        results = recommend_with_filters(selected_book, language, reading_level, mood)
        
    st.subheader("📋 Tailored Recommendations for You")
    
    if not results:
        st.warning("No tracking records could be computed for that unique entry selection. Try another choice description.")
    else:
        st.write(f"Showing top {len(results)} matches:")
        
        for book in results:
            save_history(book['Title'])
            
            with st.container():
                st.markdown("---")
                col1, col2 = st.columns([1, 4])
                
                with col1:
                    # Dynamically search and load real photo covers from the Google API
                    real_photo_url = fetch_real_book_cover(book['Title'], book['Author'])
                    st.image(real_photo_url, width=125)
                    
                with col2:
                    st.subheader(book['Title'])
                    
                    match_score = book.get('MatchCount', 3)
                    if match_score == 3:
                        st.markdown("🍏 **🎯 Perfect Match** (Aligned with all active sidebar discovery settings)")
                    else:
                        st.markdown(f"🟡 **✨ Intelligent Fallback Match** (Met {match_score}/3 selected discovery tags)")
                    
                    metric_col1, metric_col2, metric_col3 = st.columns(3)
                    with metric_col1:
                        st.write(f"✍️ **Author:** {book['Author']}")
                        st.write(f"⭐ **Rating:** {book['Rating']} / 5.0")
                    with metric_col2:
                        st.write(f"🌍 **Language:** {book['Language'].upper()}")
                        st.write(f"📘 **Pages:** {book['Pages']} pages")
                    with metric_col3:
                        st.write(f"🎭 **Vibe:** {book['Mood']}")
                        st.write(f"📈 **Level:** {book['Level']}")

# -----------------------------------
# DATA FOOTER MATRIX (TRENDING & RECENT VIEWS)
# -----------------------------------
st.markdown("---")
col_left, col_right = st.columns(2)

with col_left:
    st.header("🔥 Trending Reads")
    popular = df.sort_values('popularity_score', ascending=False).head(5)
    for i, row in popular.iterrows():
        st.write(f"🏆 **{row['title']}** by *{row.get('authors', 'Unknown')}*")

with col_right:
    st.header("🕒 Recently Viewed")
    try:
        with open(HISTORY_PATH, 'r') as f:
            history_data = json.load(f)
        history_list = history_data.get('recommended', [])
        
        if history_list:
            for item in reversed(history_list[-5:]):
                st.write(f"📖 {item}")
        else:
            st.caption("Your search history will appear here once you generate recommendations.")
    except Exception:
        st.caption("No profile history log found.")