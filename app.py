import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import ast

st.set_page_config(
    page_title="AI Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

st.markdown("""
<style>

/* Main Background */
.stApp {
    background-color: #141414;
}

/* Text Color */
h1, h2, h3, h4, h5, h6, p, label {
    color: white !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #0E1117;
}

/* Buttons */
.stButton > button {
    background-color: #E50914;
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
}

/* Selectbox */
div[data-baseweb="select"] {
    background-color: #262730;
    border-radius: 8px;
}

/* Recommendation Cards */
.movie-card {
    background-color: #1F1F1F;
    padding: 15px;
    border-radius: 12px;
    text-align: center;
    border: 1px solid #333;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.4);
}

</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="
padding:20px;
border-radius:15px;
background: linear-gradient(90deg,#E50914,#B20710);
text-align:center;
margin-bottom:20px;">
<h2 style="color:white;">🍿 Discover Your Next Favorite Movie</h2>
<p style="color:white;">AI-Powered Movie Recommendations</p>
</div>
""", unsafe_allow_html=True)


st.write(
    "Discover movies similar to your favorite films using AI-powered content-based recommendation."
)

st.image("https://images-wixmp-ed30a86b8c4ca887773594c2.wixmp.com/f/a119b6fb-d88f-467b-b758-d3855e3922a4/d3n6h4m-ed5cfcd6-4e51-4d8b-84ff-6c1de952fa44.jpg/v1/fill/w_800,h_790,q_75,strp/movie_list_by_dikaku_d3n6h4m-fullview.jpg?token=eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1cm46YXBwOjdlMGQxODg5ODIyNjQzNzNhNWYwZDQxNWVhMGQyNmUwIiwiaXNzIjoidXJuOmFwcDo3ZTBkMTg4OTgyMjY0MzczYTVmMGQ0MTVlYTBkMjZlMCIsIm9iaiI6W1t7ImhlaWdodCI6Ijw9NzkwIiwicGF0aCI6IlwvZlwvYTExOWI2ZmItZDg4Zi00NjdiLWI3NTgtZDM4NTVlMzkyMmE0XC9kM242aDRtLWVkNWNmY2Q2LTRlNTEtNGQ4Yi04NGZmLTZjMWRlOTUyZmE0NC5qcGciLCJ3aWR0aCI6Ijw9ODAwIn1dXSwiYXVkIjpbInVybjpzZXJ2aWNlOmltYWdlLm9wZXJhdGlvbnMiXX0.IpAfXQt2mjE1b9oVskUwUlgfm8_6ybd1Eg_Hq9j_Xac",
    use_container_width=True
)

st.markdown("""
<style>
.movie-card {
    background-color: #1E1E1E;
    padding: 15px;
    border-radius: 12px;
    text-align: center;
    margin: 5px;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.3);
}
.footer {
    text-align:center;
    color:gray;
    margin-top:30px;
}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<style>
section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #0E1117 0%,
        #1F2937 100%
    );
}
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown("""
# 🎬 Movie Recommender

Welcome to the AI Movie Recommendation System!

---
### 📌 Features
✅ AI Recommendations

✅ Content-Based Filtering

✅ Cosine Similarity

✅ TMDB Dataset

---
### 🛠 Tech Stack

🐍 Python

📊 Pandas

🤖 Scikit-Learn

🌐 Streamlit

---
""")

st.sidebar.markdown("---")

st.sidebar.write("🤖 AI-Powered Recommendation System")

st.sidebar.write("📊 Dataset: TMDB 5000 Movies")

st.sidebar.write("🧠 Algorithm: Cosine Similarity")

st.sidebar.markdown("---")

movies = pd.read_csv("tmdb_5000_movies.csv")
st.info(f"🎬 Total Movies Available: {len(movies)}")
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("🎬 Total Movies", len(movies))

with col2:
    st.metric("🤖 AI Model", "Active")

with col3:
    st.metric("⭐ Recommendations", "Top 5")


# Genres extract function
def extract_genres(obj):
    genres = []
    for item in ast.literal_eval(obj):
        genres.append(item['name'])
    return " ".join(genres)

movies = movies[['title', 'genres']]
movies.dropna(inplace=True)

movies['genres'] = movies['genres'].apply(extract_genres)

cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies['genres']).toarray()

similarity = cosine_similarity(vectors)

selected_movie = st.selectbox(
    "Select a Movie",
    movies['title'].values
)
st.markdown(f"""
<div style="
background:#1F1F1F;
padding:15px;
border-radius:10px;
border-left:5px solid #E50914;
margin-bottom:15px;">
<h4 style="color:white;">🎥 Selected Movie: {selected_movie}</h4>
</div>
""", unsafe_allow_html=True)


if st.button("🚀 Get Recommendations"):
    with st.spinner("🍿 Finding similar movies..."):

     movie_index = movies[movies['title'] == selected_movie].index[0]

    distances = similarity[movie_index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    st.markdown("""
    <h2 style='color:#E50914;'>
    🎯 Top Recommendations For You
    </h2>
    """, unsafe_allow_html=True)

    st.info(
        "🤖 AI compares movie genres and finds the most similar movies using cosine similarity."
    )

    for count, i in enumerate(movie_list, start=1):
        st.markdown(
            f"""
            <div style="
            background:#1F1F1F;
            padding:12px;
            border-radius:10px;
            margin-bottom:10px;">
            <h4 style="color:white;">{count}. {movies.iloc[i[0]].title}</h4>
            </div>
            """,
            unsafe_allow_html=True
        )

st.markdown("""
<hr>
<div style="text-align:center; color:gray; padding:10px;">
    🎬 Movie Recommendation System <br>
    Built with Streamlit, Machine Learning & Python ❤️
</div>
""", unsafe_allow_html=True)