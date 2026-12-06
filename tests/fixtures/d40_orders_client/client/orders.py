import httpx


def get_order(client: httpx.Client, order_id: int) -> float:
    """Fetch an order and return the discounted total from the API."""
    response = client.get(f"/api/orders/{order_id}")
    response.raise_for_status()
    payload = response.json()
    return float(payload["total_after_discount"])
