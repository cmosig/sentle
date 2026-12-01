"""``search_items`` must run one search per collection: Planetary Computer
rejects a search over collections served by different backends ("Cross-collection
searches require all collections to use the same backend", issue #102), which
is what the default Sentinel-1 + Sentinel-2 cube asked for.

Offline: the catalog is a stand-in that records the searches.
"""

from sentle import stac


class _Search:

    def __init__(self, dicts):
        self._dicts = dicts

    def items_as_dicts(self):
        return iter(self._dicts)


def _item_dict(item_id, collection):
    return {
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": item_id,
        "geometry": None,
        "bbox": None,
        "properties": {"datetime": "2023-06-01T10:00:00Z"},
        "links": [],
        "assets": {},
        "collection": collection,
    }


class _Catalog:

    def __init__(self):
        self.searches = []

    def search(self, collections, **kwargs):
        self.searches.append(dict(collections=collections, **kwargs))
        if len(collections) > 1:
            raise AssertionError("cross-collection search")
        return _Search([_item_dict(f"{collections[0]}-{i}", collections[0])
                        for i in range(2)])


class _Provider:

    def __init__(self):
        self.catalog = _Catalog()

    def open_catalog(self):
        return self.catalog


def test_one_search_per_collection():
    provider = _Provider()
    items = stac.search_items(provider,
                              ["sentinel-1-rtc", "sentinel-2-l2a"],
                              "2023-06-01/2023-06-15", (10.0, 50.0, 10.1, 50.1))

    assert [s["collections"] for s in provider.catalog.searches] == [
        ["sentinel-1-rtc"], ["sentinel-2-l2a"]]
    for search in provider.catalog.searches:
        assert search["datetime"] == "2023-06-01/2023-06-15"
        assert search["bbox"] == [10.0, 50.0, 10.1, 50.1]
    assert sorted(i.id for i in items) == [
        "sentinel-1-rtc-0", "sentinel-1-rtc-1",
        "sentinel-2-l2a-0", "sentinel-2-l2a-1"]


def test_single_collection_is_one_search():
    provider = _Provider()
    items = stac.search_items(provider, ["sentinel-2-l2a"], "2023-06-01",
                              (10.0, 50.0, 10.1, 50.1))
    assert len(provider.catalog.searches) == 1
    assert len(items) == 2
