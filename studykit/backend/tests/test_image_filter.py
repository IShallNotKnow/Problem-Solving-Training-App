import asyncio
import base64
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from processing import ImageFilter


def images(count):
    return [
        {"filename": f"{i}.png", "url": f"https://api.llamacloud.com/{i}"} for i in range(count)
    ]


@pytest.fixture
def image_filter(monkeypatch):
    async def get(self, url):
        return httpx.Response(
            200, content=b"\x89PNG" + url.split("/")[-1].encode(), request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    monkeypatch.setattr("processing._parse_tool_call", lambda result: result)
    client = MagicMock()
    client.chat.completions.create = AsyncMock()
    return ImageFilter(client)


def test_batches_resolve_reordered_decisions_before_aggregation(image_filter):
    completed = []
    active = peak = 0
    ready = asyncio.Event()

    async def classify(**kwargs):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        schema = kwargs["tools"][0]["function"]["parameters"]
        content = kwargs["messages"][1]["content"]
        assert content[0]["text"] == "<study_material>Notes</study_material>"
        slots = schema["required"]
        assert list(schema["properties"]) == slots
        assert len(content) == 1 + len(slots) * 3
        decisions = {}
        for i, alias in enumerate(slots):
            start, block, end = content[1 + 3 * i : 4 + 3 * i]
            assert start["text"] == f"BEGIN IMAGE img_{i}"
            assert end["text"] == f"END IMAGE img_{i}"
            data = base64.b64decode(block["image_url"]["url"].split(",")[1])
            number = int(data[4:])
            keep = number % 2 == 0
            decisions[alias] = {
                "keep": keep,
                "description": f"Graph {number} ({alias})" if keep else None,
            }
        if active == 3:
            ready.set()
        await asyncio.wait_for(ready.wait(), timeout=2)
        if number == 3:
            await asyncio.sleep(0)
        completed.append(number)
        active -= 1
        return dict(reversed(decisions.items()))

    create = image_filter.client.chat.completions.create
    create.side_effect = classify
    source = images(14)
    kept, descriptions = asyncio.run(image_filter.semantic_filter(source, "Notes"))
    assert create.await_count == 4
    assert completed[0] != 3
    assert peak == 3
    assert source == images(14)
    assert kept == source[::2]
    assert descriptions == {f"{i}.png": f"Graph {i} ({i}.png)" for i in range(0, 14, 2)}


def test_failed_preparation_compacts_slots_and_skips_empty_batches(image_filter):
    source = images(8)
    for i in [1, 4, 5, 6, 7]:
        source[i]["url"] = "https://invalid.example/image"
    create = image_filter.client.chat.completions.create
    create.return_value = {
        "img_0": {"keep": False, "description": None},
        "img_1": {"keep": True, "description": "Plot"},
        "img_2": {"keep": False, "description": None},
    }
    assert asyncio.run(image_filter.semantic_filter(source, "")) == ([source[2]], {"2.png": "Plot"})
    create.assert_awaited_once()
    tool = create.await_args.kwargs["tools"][0]
    assert tool["function"]["parameters"]["required"] == ["img_0", "img_1", "img_2"]


def test_unexpected_keys_do_not_cross_batches(image_filter):
    source = images(5)
    keep = {"keep": True, "description": "Plot"}

    async def classify(**kwargs):
        slots = kwargs["tools"][0]["function"]["parameters"]["required"]
        if len(slots) == 4:
            return {"img_0": keep, "img_1": keep, "img_2": keep, "img_4": keep}
        return {"img_0": keep}

    image_filter.client.chat.completions.create.side_effect = classify
    assert asyncio.run(image_filter.semantic_filter(source, "")) == ([source[4]], {"4.png": "Plot"})
