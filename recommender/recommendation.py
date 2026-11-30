"""Satu-satunya tempat yang menyambungkan A* dan Hill Climbing generik dengan data film."""

import random
import sqlite3

from recommender import config, database
from recommender.astar import a_star_search
from recommender.hill_climbing import hill_climbing
from recommender.models import Movie
from recommender.results import (
    ClimbResult,
    Goal,
    PathStep,
    RecommendationResult,
    RecommendedMovie,
    SeedMatch,
)
from recommender.similarity import Features, features, shared_details, similarity_between


class RecommendationService:
    def __init__(self, connection: sqlite3.Connection, data: tuple | None = None) -> None:
        self.connection = connection
        self.data = data  # data statis (film, fitur, graf) yang boleh dipakai bersama antar request
        self.movies: dict[int, Movie] = {}
        self.features: dict[int, Features] = {}
        self.graph: dict[int, dict[int, float]] = {}  # movie_id -> {neighbor_id: cost}
        self.edge_reasons: dict[tuple[int, int], str] = {}
        self.seed_ids: list[int] = []
        self.heuristic_memo: dict[int, float] = {}  # setiap film dihitung paling banyak sekali per request

    def recommend(self, seed_movies: list[Movie]) -> RecommendationResult:
        self.load_movies_and_graph()
        self.seed_ids = [movie.id for movie in seed_movies]
        self.heuristic_memo = {}

        search = a_star_search(
            starts=self.seed_ids,
            neighbors=lambda node: self.graph.get(node, {}),
            heuristic=self.heuristic,
            is_goal=lambda node: node not in self.seed_ids,
            goal_limit=config.ASTAR["candidate_limit"],
            max_expansions=config.ASTAR["max_expansions"],
        )

        climb = self.select_diverse_set(search.goals)

        return RecommendationResult(
            seeds=seed_movies,
            items=self.build_items(climb, search.goals),
            search=search,
            climb=climb,
            titles={movie_id: movie.title for movie_id, movie in self.movies.items()},
        )

    def heuristic(self, node: int) -> float:
        """
        h(n) = 1 − rata-rata sim(n, film pilihan).

        Semakin mirip dengan selera pengguna, semakin kecil. Tidak dijamin admissible:
        tujuannya mengurutkan kandidat, bukan mencari jalur terpendek.
        """
        if node not in self.heuristic_memo:
            similarities = [
                similarity_between(self.features[node], self.features[seed_id]) for seed_id in self.seed_ids
            ]
            self.heuristic_memo[node] = 1 - sum(similarities) / len(similarities)

        return self.heuristic_memo[node]

    def select_diverse_set(self, goals: list[Goal]) -> ClimbResult:
        settings = config.HILL_CLIMBING

        # State awal = kandidat dengan f terkecil.
        candidate_ids = [goal.node for goal in sorted(goals, key=lambda goal: goal.f)]
        if not candidate_ids:
            return ClimbResult(best_state=[], best_score=0.0, best_restart=1, log={}, duration_ms=0.0)
        state_size = min(settings["result_size"], len(candidate_ids))

        relevance = {movie_id: 1 - self.heuristic(movie_id) for movie_id in candidate_ids}
        similarity_matrix = self.similarity_matrix(candidate_ids)

        return hill_climbing(
            pool=candidate_ids,
            initial_state=candidate_ids[:state_size],
            state_size=state_size,
            score=lambda state: self.score(state, relevance, similarity_matrix),
            restarts=settings["restarts"],
            max_iterations=settings["max_iterations"],
            randomizer=random.Random(settings["seed"]),
        )

    @staticmethod
    def score(state: list[int], relevance: dict[int, float], similarity_matrix: dict[tuple[int, int], float]) -> float:
        """
        skor(state) = 0.7 · rata-rata relevansi + 0.3 · keragaman
        keragaman   = rata-rata (1 − sim(a, b)) untuk semua pasangan di state

        Hanya membaca nilai yang sudah dihitung, karena fungsi ini dipanggil ratusan kali per iterasi.
        """
        average_relevance = sum(relevance[movie_id] for movie_id in state) / len(state)

        pairs = [(a, b) for i, a in enumerate(state) for b in state[i + 1 :]]
        diversity = sum(1 - similarity_matrix[pair] for pair in pairs) / len(pairs) if pairs else 0.0

        return (
            config.HILL_CLIMBING["relevance_weight"] * average_relevance
            + config.HILL_CLIMBING["diversity_weight"] * diversity
        )

    def similarity_matrix(self, candidate_ids: list[int]) -> dict[tuple[int, int], float]:
        """sim untuk semua pasangan kandidat dihitung sekali (30 kandidat = 435 pasangan)."""
        matrix = {}

        for i, a in enumerate(candidate_ids):
            for b in candidate_ids[i + 1 :]:
                matrix[(a, b)] = matrix[(b, a)] = similarity_between(self.features[a], self.features[b])

        return matrix

    def build_items(self, climb: ClimbResult, goals: list[Goal]) -> list[RecommendedMovie]:
        path_by_goal = {goal.node: goal.path for goal in goals}
        best_log = climb.log.get(climb.best_restart, [])
        added_at = {step.added: step.iteration for step in best_log if step.added is not None}

        items = [
            RecommendedMovie(
                movie=self.movies[movie_id],
                relevance=1 - self.heuristic(movie_id),
                path=self.describe_path(path_by_goal[movie_id]),
                matches=self.seed_matches(movie_id),
                added_at=added_at.get(movie_id),
            )
            for movie_id in climb.best_state
        ]

        # Hill Climbing menentukan isi daftar; urutan tampil memakai relevansi (paling mirip di nomor 1).
        return sorted(items, key=lambda item: item.relevance, reverse=True)

    def seed_matches(self, movie_id: int) -> list[SeedMatch]:
        """Alasan rekomendasi: apa saja yang sama antara film ini dan tiap film pilihan."""
        matches = [
            SeedMatch(
                seed=self.movies[seed_id],
                similarity=similarity_between(self.features[movie_id], self.features[seed_id]),
                reasons=shared_details(self.features[movie_id], self.features[seed_id]),
            )
            for seed_id in self.seed_ids
        ]
        return sorted((match for match in matches if match.reasons), key=lambda match: match.similarity, reverse=True)

    def describe_path(self, path: list[int]) -> list[PathStep]:
        return [
            PathStep(self.movies[a], self.movies[b], self.edge_reasons[(a, b)])
            for a, b in zip(path, path[1:], strict=False)
        ]

    @staticmethod
    def load_data(connection: sqlite3.Connection) -> tuple:
        """Dipanggil sekali saat aplikasi start. Hasilnya hanya dibaca, jadi aman dipakai bersama."""
        movies = database.load_movies(connection)
        movie_features = {movie_id: features(movie) for movie_id, movie in movies.items()}
        graph: dict[int, dict[int, float]] = {}
        edge_reasons: dict[tuple[int, int], str] = {}

        for edge in database.load_edges(connection):
            graph.setdefault(edge["movie_id"], {})[edge["neighbor_id"]] = edge["cost"]
            edge_reasons[(edge["movie_id"], edge["neighbor_id"])] = edge["reason"]

        return movies, movie_features, graph, edge_reasons

    def load_movies_and_graph(self) -> None:
        if self.data is None:
            self.data = self.load_data(self.connection)

        self.movies, self.features, self.graph, self.edge_reasons = self.data
