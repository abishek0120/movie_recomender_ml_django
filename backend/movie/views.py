from django.shortcuts import render
from .movie_recommender import MovieRecommender

recommender = MovieRecommender()

def recommend_movies(request):
    movies = recommender.movies['title'].tolist()
    title = request.GET.get('title')
    
    recommended = recommender.recommend(title) if title else []
    
    return render(request, 'recommend.html', {
        'movies': movies,
        'recommended': recommended
    })
