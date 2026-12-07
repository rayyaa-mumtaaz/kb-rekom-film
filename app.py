"""Web lokal: hanya untuk input film dan menampilkan hasil. Jalankan: python app.py"""
import random
from pathlib import Path

from flask import Flask, render_template, request

from recommender import config, database
from recommender.recommendation import RecommendationService
from recommender.validation import validate_titles


def create_app(database_path: Path | str = config.DATABASE_PATH) -> Flask:
    app = Flask(__name__)

    connection = database.connect(database_path)
    data = RecommendationService.load_data(connection)  # dimuat sekali saat start
    movies_by_title = {movie.title: movie for movie in data[0].values()}
    titles = sorted(movies_by_title)
    suggestion_pool = [movie for movie in data[0].values() if movie.overview]  # hanya film yang punya sinopsis

    def render_home(errors: list[str] | None = None, old_titles: list[str] | None = None, status: int = 200):
        return (
            render_template(
                "home.html",
                titles=titles,
                errors=errors or [],
                old_titles=old_titles or [],
                input_count=config.SEEDS["max"],
                required_count=config.SEEDS["min"],
                suggestions=random.sample(suggestion_pool, min(5, len(suggestion_pool))),
            ),
            status,
        )

    @app.get("/")
    def home():
        return render_home()

    @app.post("/recommend")
    def recommend():
        raw_titles = request.form.getlist("movies")
        selected_titles, errors = validate_titles(raw_titles, set(titles))

        if errors:
            return render_home(errors, raw_titles, status=422)

        # Service dibuat baru per request: seed_ids dan heuristic_memo tidak dibagi antar request.
        service = RecommendationService(connection, data)
        result = service.recommend([movies_by_title[title] for title in selected_titles])
        return render_template(
            "result.html",
            result=result,
            weights=config.WEIGHTS,
            climb_settings=config.HILL_CLIMBING,
            candidate_limit=config.ASTAR["candidate_limit"],
        )

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
