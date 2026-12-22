from unittest.mock import Mock

import numpy as np
from app.retrieval import LocalIndex


def test_offline_index():
    encoder = Mock()
    encoder.encode.side_effect = lambda texts, **_: np.ones((len(texts), 768))
    store = Mock()
    index = store.get_or_create_collection.return_value
    index.count.side_effect = [0, 2, 0]
    index.query.return_value = {"ids": [["1", "0"]]}
    rank = LocalIndex(encoder, store, "test-revision")
    assert rank("rattle", ["a", "b"]) == [1, 0]
    assert index.upsert.call_args.kwargs["ids"] == ["0", "1"]
    rank("whine", ["a", "b"])
    index.upsert.assert_called_once()
    rank("whine", ["a", "c"])
    names = [c.kwargs["name"] for c in store.get_or_create_collection.call_args_list]
    assert names[0] == names[1] != names[2]
    assert encoder.encode.call_args.kwargs["normalize_embeddings"]
    assert rank("", ["a"]) == []
