import streamlit as st
import pandas as pd
import joblib
from fuzzywuzzy import process
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------------
# Load models and data
# --------------------------------------------------------
X_cf, user_mapper_cf, movie_mapper_cf, user_inv_mapper_cf, movie_inv_mapper_cf = joblib.load('movie_recommendation_model_cf.pkl')
movies = pd.read_csv('movies.csv')
tfidf_matrix = joblib.load('tfidf_matrix.joblib')

# --------------------------------------------------------
# Preprocessing for robust content-based filtering
# --------------------------------------------------------
movies['genres'] = movies['genres'].fillna('').astype(str).str.replace('|', ' ', regex=False)
movies['title'] = movies['title'].fillna('').astype(str)
movies['title_clean'] = movies['title'].str.replace(r"\(\d{4}\)", "", regex=True).str.strip()

# --------------------------------------------------------
# Content-Based Recommendation Function with Diversity
# --------------------------------------------------------
@st.cache_resource
def get_content_based_recommendations(title_string, n_recommendations=10):
    match = process.extractOne(title_string, movies['title'])
    if not match:
        st.warning("No close match found.")
        return []

    idx = movies[movies['title'] == match[0]].index[0]
    target_vec = tfidf_matrix[idx]
    similarities = cosine_similarity(target_vec, tfidf_matrix).flatten()

    sim_scores = list(enumerate(similarities))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    selected_title_clean = movies.loc[idx, 'title_clean']
    filtered_sim_scores = [i for i in sim_scores[1:] if movies.loc[i[0], 'title_clean'] != selected_title_clean]

    similar_movies = [i[0] for i in filtered_sim_scores[:n_recommendations]]
    return similar_movies

# --------------------------------------------------------
# Collaborative Filtering Function
# --------------------------------------------------------
def find_similar_movies(movie_id, X, movie_mapper, movie_inv_mapper, k, metric='cosine'):
    X = X.T

    if movie_id not in movie_mapper:
        st.write(f"Movie ID {movie_id} not found in the dataset.")
        return []

    movie_ind = movie_mapper[movie_id]
    movie_vec = X[movie_ind]
    kNN = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", metric=metric)
    kNN.fit(X)
    neighbour = kNN.kneighbors(movie_vec.reshape(1, -1), return_distance=False)
    neighbour_ids = [movie_inv_mapper[n] for n in neighbour.flatten()[1:]]

    return neighbour_ids

# --------------------------------------------------------
# Streamlit Layout
# --------------------------------------------------------
st.set_page_config(page_title="Movie Recommendation System", layout="wide")

st.title("🎬 Movie Recommendation System")
st.markdown("Enter a movie you like to get personalized recommendations.")

# Sidebar for user input
st.sidebar.header("Find Your Next Favorite Movie")
title_input = st.sidebar.text_input("Movie Title:")
num_recommendations = st.sidebar.slider("Number of Recommendations:", 1, 10, 5)

if st.sidebar.button("Get Recommendations"):
    closest_match = process.extractOne(title_input, movies['title'])

    if closest_match:
        closest_match_title = closest_match[0]
        st.sidebar.write(f"Closest match found: {closest_match_title}")
        movie_id = movies[movies['title'] == closest_match_title]['movieId'].values[0]

        # Collaborative Filtering Recommendations
        similar_movies_cf = find_similar_movies(movie_id, X_cf, movie_mapper_cf, movie_inv_mapper_cf, k=num_recommendations)

        # Content-Based Recommendations with diversity filtering
        similar_movies_content = get_content_based_recommendations(closest_match_title, n_recommendations=num_recommendations)

        col1, col2 = st.columns(2)

        with col1:
            st.header("🔗 Collaborative Filtering Recommendations")
            if similar_movies_cf:
                for cf_movie in similar_movies_cf:
                    try:
                        movie_title = movies[movies['movieId'] == cf_movie]['title'].values[0]
                        st.markdown(f"- **{movie_title}**")
                    except:
                        st.markdown(f"- Movie ID {cf_movie}")
            else:
                st.write("No recommendations found.")

        with col2:
            st.header("🎥 Content-Based Recommendations")
            if similar_movies_content:
                for content_movie in similar_movies_content:
                    st.markdown(f"- **{movies['title'].iloc[content_movie]}**")
            else:
                st.write("No recommendations found.")

    else:
        st.sidebar.write("Movie not found.")
