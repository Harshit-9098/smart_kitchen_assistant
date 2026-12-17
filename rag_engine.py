import base64
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

DEFAULT_RECIPES = """
Recipe: Paneer Bhurji
Ingredients needed: 200g Paneer, 2 Tomatoes, 1 Onion, 2 Green Chilies, oil, turmeric, salt, garam masala.
Steps:
1. Heat a little oil in a pan and sauté finely chopped onions and green chilies.
2. Add finely chopped tomatoes, salt, and turmeric, and cook until soft.
3. Stir in crumbled paneer and garam masala, then cook for 4-5 minutes.

Recipe: Masala Tomato Onion Scramble
Ingredients needed: 2 Tomatoes, 2 Onions, 2 Green Chilies, spices.
Steps:
1. Finely chop the onions, tomatoes, and green chilies.
2. Sauté with spices until cooked and serve warm with roti or paratha.
"""


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


class RecipeRAG:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.vectorstore = None
        self._build_default_index()

    def _add_texts_to_index(self, texts: list[str]) -> int:
        clean_texts = [t.strip() for t in texts if t and t.strip()]
        if not clean_texts:
            return 0
        splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=60)
        chunks = splitter.create_documents(clean_texts)
        if not chunks:
            return 0
        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vectorstore.add_documents(chunks)
        return len(chunks)

    def _build_default_index(self):
        os.makedirs("data", exist_ok=True)
        default_file = os.path.join("data", "sample_recipes.txt")
        if not os.path.exists(default_file):
            with open(default_file, "w", encoding="utf-8") as f:
                f.write(DEFAULT_RECIPES)

        docs = TextLoader(default_file, encoding="utf-8").load()
        self._add_texts_to_index([d.page_content for d in docs])

    def add_pdf(self, pdf_path: str) -> int:
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()
        return self._add_texts_to_index([p.page_content for p in pages])

    def add_image(self, image_path: str) -> int:
        with open(image_path, "rb") as f:
            b64_img = base64.b64encode(f.read()).decode("utf-8")

        ext = os.path.splitext(image_path)[1].lower().lstrip(".")
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png"

        vision_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.1)
        msg = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": (
                        "Extract all recipe names, ingredients, quantities, and cooking steps "
                        "clearly from this image. If there is food or grocery text, extract it cleanly."
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64_img}"},
                },
            ]
        )
        response = vision_llm.invoke([msg])
        extracted_text = _extract_text(response.content)
        return self._add_texts_to_index([extracted_text])

    def search(self, query: str, k: int = 3) -> str:
        if self.vectorstore is None:
            return "No recipe knowledge base is available."
        results = self.vectorstore.similarity_search(query, k=k)
        if not results:
            return "No matching recipe found."
        return "\n---\n".join([doc.page_content for doc in results])


