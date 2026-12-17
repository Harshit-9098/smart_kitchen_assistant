import os
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

from mcp_tools import (
    get_inventory,
    get_shopping_list,
    add_item,
    use_item,
    calculate_calories,
)
from rag_engine import RecipeRAG

load_dotenv()

SYSTEM_PROMPT = """
You are Smart Kitchen Assistant, a helpful, concise culinary and kitchen inventory agent.
Always reply clearly and naturally in English.

Key rules:
1. When the user asks about an uploaded recipe screenshot, image, or PDF, NEVER say "I cannot see the screenshot" or "I cannot view images". Any uploaded image or PDF has already been processed via vision/document extraction and indexed into the recipe knowledge base.
2. Always use `search_recipe_knowledge` with relevant dish names, ingredients, or keywords from the user's question to retrieve recipes or details from the knowledge base (including newly uploaded screenshots or PDFs).
3. Use inventory tools (`get_inventory`, `add_item`, `use_item`) and `get_shopping_list` whenever checking stock, cooking/using ingredients, or logging bought groceries.
4. Use `calculate_calories` when estimating meal or ingredient calories.
"""


def build_agent(rag: RecipeRAG):
    @tool
    def search_recipe_knowledge(query: str) -> str:
        """Search the recipe knowledge base (default recipes, uploaded PDFs, and uploaded recipe screenshots/images)."""
        return rag.search(query)

    @tool
    def fetch_inventory() -> str:
        """Fetch all current items and quantities from the kitchen inventory."""
        items = get_inventory()
        if not items:
            return "Inventory is empty."
        return "\n".join(
            f"- {i['name']}: {i['quantity']} {i['unit']} (min threshold: {i['min_threshold']} {i['unit']})"
            for i in items
        )

    @tool
    def fetch_shopping_list() -> str:
        """Fetch items that are low in stock or needed in the shopping list."""
        items = get_shopping_list()
        if not items:
            return "Shopping list is currently empty."
        return "\n".join(f"- {i['name']}: {i['needed_qty']} {i['unit']}" for i in items)

    @tool
    def add_inventory_item(
        name: str,
        quantity: float,
        unit: str = "pcs",
        min_threshold: float = 1.0,
        calories_per_unit: float = 50.0,
    ) -> str:
        """Add or increase stock quantity of a grocery/kitchen item."""
        return add_item(
            name=name,
            quantity=quantity,
            unit=unit,
            min_threshold=min_threshold,
            calories_per_unit=calories_per_unit,
        )

    @tool
    def consume_inventory_item(name: str, quantity_used: float) -> str:
        """Deduct used ingredient quantity from kitchen inventory after cooking."""
        return use_item(name=name, quantity_used=quantity_used)

    @tool
    def estimate_calories(items: list[dict]) -> str:
        """Calculate estimated calories for a list of items, e.g. [{"name": "Paneer", "qty": 200}]."""
        res = calculate_calories(items)
        lines = [f"Total Estimated Calories: ~{res['total_calories']} kcal"]
        lines.extend(f"- {b}" for b in res.get("breakdown", []))
        return "\n".join(lines)

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2)
    tools = [
        search_recipe_knowledge,
        fetch_inventory,
        fetch_shopping_list,
        add_inventory_item,
        consume_inventory_item,
        estimate_calories,
    ]

    return create_react_agent(
        model=llm,
        tools=tools,
        prompt=SystemMessage(content=SYSTEM_PROMPT),
    )

