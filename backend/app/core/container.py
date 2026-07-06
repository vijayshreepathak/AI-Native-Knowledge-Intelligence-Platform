"""Dependency injection container."""

from functools import lru_cache

from app.config import Settings, get_settings
from app.repositories.article_repository import ArticleRepository
from app.repositories.bookmark_repository import BookmarkRepository
from app.repositories.entity_repository import EntityRepository
from app.repositories.history_repository import HistoryRepository
from app.services.autocomplete.autocomplete_service import AutocompleteService
from app.services.indexing.indexing_service import IndexingService
from app.services.search.search_service import SearchService


class Container:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    @property
    def article_repository(self) -> ArticleRepository:
        return ArticleRepository()

    @property
    def entity_repository(self) -> EntityRepository:
        return EntityRepository()

    @property
    def bookmark_repository(self) -> BookmarkRepository:
        return BookmarkRepository()

    @property
    def history_repository(self) -> HistoryRepository:
        return HistoryRepository()

    @property
    def search_service(self) -> SearchService:
        return SearchService(self.settings)

    @property
    def autocomplete_service(self) -> AutocompleteService:
        return AutocompleteService(self.settings)

    @property
    def indexing_service(self) -> IndexingService:
        return IndexingService(self.settings)


@lru_cache
def get_container() -> Container:
    return Container()
