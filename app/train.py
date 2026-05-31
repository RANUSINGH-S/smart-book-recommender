import os
import pickle
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def clean_and_prepare_data(csv_path):
    print("🚀 Step 1: Loading and Cleaning Raw Dataset...")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"❌ Could not find raw dataset at: {csv_path}")
        
    df = pd.read_csv(csv_path)
    
    # Strip hidden whitespaces out of headers (e.g. '  num_pages')
    df.columns = df.columns.str.strip()
    
    # Clean and cast numeric variables
    numeric_cols = ['average_rating', 'ratings_count', 'text_reviews_count', 'num_pages']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
    # Standardize text inputs to prevent vectorizer runtime errors
    text_cols = ['title', 'authors', 'publisher', 'language_code']
    for col in text_cols:
        df[col] = df[col].fillna('').astype(str).str.strip()
        
    return df

def engineer_features(df):
    print("✨ Step 2: Engineering Custom Mood, Reading Levels & Scales...")
    
    # Custom rule-based string classification mapping
    def assign_mood(title):
        title_lower = title.lower()
        if any(w in title_lower for w in ['love', 'romance', 'heart', 'girl', 'marriage']):
            return 'Romantic'
        elif any(w in title_lower for w in ['history', 'war', 'empire', 'world', 'king', 'chronicles']):
            return 'Adventure'
        elif any(w in title_lower for w in ['dark', 'death', 'murder', 'secret', 'shadow', 'vampire', 'witch']):
            return 'Dark'
        elif any(w in title_lower for w in ['life', 'wisdom', 'mind', 'power', 'art', 'guide', 'success']):
            return 'Motivational'
        else:
            return 'General'

    df['mood'] = df['title'].apply(assign_mood)
    
    # Categorization mapping for physical book length parameters
    df['reading_level'] = df['num_pages'].apply(
        lambda p: 'Quick Read' if p <= 150 else ('Moderate' if p <= 400 else 'Advanced / Deep Dive')
    )
    
    # Compress raw rating variances using log scaling conversions
    df['popularity_score'] = np.log1p(df['ratings_count'])
    
    return df

def build_recommendation_matrix(df):
    print("🧠 Step 3: Vectorizing Text Metadata Soup with TF-IDF...")
    
    # Combine individual token strings into unified description soups
    df['soup'] = (
        df['title'] + " " + 
        df['authors'] + " " + 
        df['publisher'] + " " + 
        df['mood'] + " " + 
        df['reading_level']
    )
    
    # Strip punctuations and convert everything to lowercase
    df['soup'] = df['soup'].apply(lambda x: re.sub(r'[^a-zA-Z0-9\s]', '', x.lower()))
    
    # Instantiate text extraction vectors
    tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
    tfidf_matrix = tfidf.fit_transform(df['soup'])
    
    print("📐 Step 4: Computing High-Precision Cosine Similarity Matrices...")
    similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    # Cast downwards to float32 to save disk storage space while protecting model accuracy
    similarity_matrix = similarity_matrix.astype(np.float32)
    
    return similarity_matrix

def save_artifacts(df, similarity_matrix, output_dir):
    print(f"💾 Step 5: Exporting System Model Artifacts to {output_dir}...")
    os.makedirs(output_dir, exist_ok=True)
    
    books_path = os.path.join(output_dir, "books.pkl")
    with open(books_path, "wb") as f:
        pickle.dump(df, f, protocol=pickle.HIGHEST_PROTOCOL)
        
    similarity_path = os.path.join(output_dir, "similarity.pkl")
    with open(similarity_path, "wb") as f:
        pickle.dump(similarity_matrix, f, protocol=pickle.HIGHEST_PROTOCOL)
        
    print(f"✅ Export Successful!\n   -> Written: {books_path}\n   -> Written: {similarity_path}")

def verify_generated_artifacts(output_dir):
    print("\n⏳ Step 6: Running Pipeline Self-Test Verification...")
    books_path = os.path.join(output_dir, "books.pkl")
    similarity_path = os.path.join(output_dir, "similarity.pkl")
    
    # Verify Books Dataframe
    with open(books_path, 'rb') as f:
        test_df = pickle.load(f)
    print(f"   📊 verification success: books.pkl Shape -> {test_df.shape}")
    print(f"   📖 Sample Books Tracked: {list(test_df['title'].head(2))}")
    
    # Verify Distance Array Configuration Matrix
    with open(similarity_path, 'rb') as f:
        test_sim = pickle.load(f)
    print(f"   📐 verification success: similarity.pkl Shape -> {test_sim.shape}")
    print(f"   ✨ Array Matrix check value: {test_sim[0][0]:.1f}")


if __name__ == "__main__":
    # Dynamically find paths when running inside the app/ subfolder
    APP_DIR = os.path.dirname(os.path.abspath(__file__)) 
    BASE_DIR = os.path.dirname(APP_DIR)                 
    
    CSV_FILE_PATH = os.path.join(BASE_DIR, "Book_Recommendation.csv")
    MODELS_OUTPUT_DIR = os.path.join(BASE_DIR, "models")
    
    try:
        # Run standard sequential operations workflow
        processed_df = clean_and_prepare_data(CSV_FILE_PATH)
        processed_df = engineer_features(processed_df)
        sim_matrix = build_recommendation_matrix(processed_df)
        save_artifacts(processed_df, sim_matrix, MODELS_OUTPUT_DIR)
        
        # Run verification checks natively inside the pipeline sequence
        verify_generated_artifacts(MODELS_OUTPUT_DIR)
        
        print("\n🎉 Training Pipeline completed perfectly! Your application is ready.")
        
    except Exception as e:
        print(f"\n❌ Pipeline execution failed due to error: {str(e)}")

import pickle
import pandas as pd

print("⏳ Opening books.pkl...")
try:
    with open('models/books.pkl', 'rb') as f:
        df = pickle.load(f)
    
    print("\n✅ Success! books.pkl loaded.")
    print(f"Dataset Shape: {df.shape} (Books, Columns)")
    print("\n--- First 3 Books in your Database ---")
    print(df[['title', 'authors', 'average_rating']].head(3))

except FileNotFoundError:
    print("❌ Could not find models/books.pkl. Check your folder path!")
except Exception as e:
    print(f"❌ Error opening file: {e}")

print("\n-------------------------------------------")

print("⏳ Opening similarity.pkl...")
try:
    with open('models/similarity.pkl', 'rb') as f:
        similarity = pickle.load(f)
    
    print("\n✅ Success! similarity.pkl loaded.")
    print(f"Similarity Matrix Shape: {similarity.shape}")
    print(f"Sample distance value between book 0 and book 1: {similarity[0][1]}")

except FileNotFoundError:
    print("❌ Could not find models/similarity.pkl.")
except Exception as e:
    print(f"❌ Error opening file: {e}")