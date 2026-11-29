from fastapi import FastAPI
from pydantic import BaseModel


class OrderResponse(BaseModel):
    order_id: int
    total_after_discount: float


app = FastAPI()


@app.get("/api/orders/{order_id}", response_model=OrderResponse)
def get_order(order_id: int) -> OrderResponse:
    """Return an order including its discounted total."""
    order = load_order(order_id)
    return OrderResponse(
        order_id=order.id,
        total_after_discount=order.total_after_discount,
    )


def load_order(order_id: int):
    """Fixture implementation for loading an order."""
    raise NotImplementedError
