import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from django.conf import settings
import joblib  

class MovieRecommender:
    def __init__(self):
        self.csv_path = os.path.join(settings.BASE_DIR, 'movie', 'movie_list.csv')
        self.model_path = os.path.join(settings.BASE_DIR, 'movie', 'movie_recommender_model.pkl')

        if os.path.exists(self.model_path):
            self._load_model()
        else:
            self._prepare_model()

    def _prepare_model(self):
        # Read CSV
        self.movies = pd.read_csv(self.csv_path)
        self.movies = self.movies.dropna(subset=['overview'])
        
        # Prepare the TF-IDF model and compute cosine similarity
        tfidf = TfidfVectorizer(stop_words='english')
        self.movies['overview'] = self.movies['overview'].fillna('')
        tfidf_matrix = tfidf.fit_transform(self.movies['overview'])
        self.cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
        self.indices = pd.Series(self.movies.index, index=self.movies['title']).drop_duplicates()

        # Save the precomputed model
        self._save_model()

    def _save_model(self):
        # Save the model and similarity matrix to a file
        joblib.dump({
            'movies': self.movies,
            'cosine_sim': self.cosine_sim,
            'indices': self.indices
        }, self.model_path)

    def _load_model(self):
        # Load the precomputed model
        model = joblib.load(self.model_path)
        self.movies = model['movies']
        self.cosine_sim = model['cosine_sim']
        self.indices = model['indices']

    def recommend(self, title, num_recommendations=5):
        if title not in self.indices:
            return []
        idx = self.indices[title]
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:num_recommendations+1]
        movie_indices = [i[0] for i in sim_scores]
        return self.movies[['title', 'overview']].iloc[movie_indices].to_dict(orient='records')
