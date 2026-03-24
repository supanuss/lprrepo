from __future__ import annotations

from functools import lru_cache

from central_api.adapters.base import CountryAdapter
from central_api.adapters.laos import LaosAdapter
from central_api.adapters.malaysia import MalaysiaAdapter
from central_api.adapters.thailand import ThailandAdapter


COUNTRY_ALIASES = {
    "auto": "auto",
    "laos": "laos",
    "lao": "laos",
    "la": "laos",
    "malaysia": "malaysia",
    "my": "malaysia",
    "thailand": "thailand",
    "thai": "thailand",
    "th": "thailand",
}


class CountryRegistry:
    def __init__(self, adapters: list[CountryAdapter]) -> None:
        self._adapters = {adapter.code: adapter for adapter in adapters}

    def list(self) -> list[CountryAdapter]:
        return list(self._adapters.values())

    def get(self, code: str) -> CountryAdapter:
        return self._adapters[code]

    def normalize_country(self, country: str) -> str:
        normalized = COUNTRY_ALIASES.get(country.strip().lower())
        if normalized is None:
            available = ", ".join(["auto", *sorted(self._adapters.keys())])
            raise ValueError(f"Unsupported country '{country}'. Available values: {available}")
        return normalized


@lru_cache(maxsize=1)
def get_registry() -> CountryRegistry:
    return CountryRegistry(
        adapters=[
            LaosAdapter(),
            MalaysiaAdapter(),
            ThailandAdapter(),
        ]
    )
